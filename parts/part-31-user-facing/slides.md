% Part 31 — The user-facing layer
% Fullstack LLM Engineering

# One API, three front ends

## What the brief asks for

- One streaming endpoint: metadata, chunks, done
- A terminal client, a browser page, a Gradio app
- All three read the same bytes
- Behind it, this product's own retrieval

::: notes
The endpoint is a FastAPI route, POST /chat/stream. The terminal client is written
against the standard library, the page is TypeScript over a fetch reader, and the
Gradio app uses the terminal client's reader. Most of what follows is measured with
no model; where a claim depends on a real browser, it was recorded.
:::

## Four audited front ends, as data

| Front end | Streams | Remembers | Cites |
|---|---|---|---|
| audited Gradio | yes | no | yes |
| Chainlit chat | yes | yes | no |
| digital twin | no | yes | no |
| Next.js page | yes | no | no |
| this product | yes | yes | yes |

::: notes
fsllm.frontend.DESIGNS holds where each keeps the conversation, where it keeps the
key to it, what reaches retrieval on a follow-up, whether it streams and whether it
cites. None of the four has all three, and that is computed from the data rather
than quoted from the table of contents.
:::

## Four decisions no stream makes visible

- Which transport reads the bytes
- How bytes become events
- The order a client asks what a frame is
- Where the conversation lives

::: notes
Every audited front end took at least one of them in a way that forecloses another.
The chapter takes them in that order, then citations, then what one answer has to
carry for anybody to report a bug about it.
:::

# The commit point

## A retry after the first word

```
attempt 1: "[fake:fake-echo] budget" -- fails
attempt 2: the whole answer, from the start
the screen: the half, then the whole answer

```

- A ladder that retries a stream prints twice
- Rule five: never retry past the commit point

::: notes
The fake provider can fail mid-generation. With the old ladder the screen reads the
first two pieces of the answer and then the whole answer again underneath them.
:::

## StreamInterrupted

- Before the first piece: retried, as ever
- After it: raised, carrying what was delivered
- The cause is still classified
- Part 29's status finding, one layer in

::: notes
In Part 29 a streamed response's status code was fixed when the response object was
returned. Here the right to retry ends when the first word is handed over.
retry_call takes a committed predicate and the harness passes whether anything was
delivered.
:::

## Every mid-stream failure follows a 200

```
anthropic 1.0.0  overloaded_error mid-stream
  -> APIStatusError, status_code 200
openai 3.3.1     an error inside a stream
  -> a bare APIError

```

- Classified by status, an overload is permanent
- Both providers now read the error's own type

::: notes
Both were driven through the SDKs' real parsers over a mock transport. The openai
error is neither the status error nor the connection error the plain call catches,
so it escaped unclassified and was never retried, even before the first word.
:::

## Time to first text has a field

- Part 27: recorded nowhere, here or in the pool
- Completion.first_text_s, on a streamed call
- latency.absent: from none to record
- On the fake path: measured and meaningless

# The transport

## Which browser API reads which endpoint

| Endpoint | Method | Type | EventSource |
|---|---|---|---|
| audited stream | POST | text/plain | blocked, 3 ways |
| Next.js idea | GET | event-stream | reads |
| named events | GET | event-stream | silent |
| this product | POST | event-stream | blocked, 2 ways |

::: notes
EventSource implements the grammar correctly and reconnects by itself, and can only
send a GET with no body and no custom headers. It also only reads text/event-stream,
and onmessage hears only unnamed events. A fetch reader can send anything and parses
nothing.
:::

## Nowhere to put a conversation

- EventSource: a GET, no body, no headers
- A conversation would go in the query string
- Bounded, and written to every access log
- So the page reads the stream with fetch

::: notes
receive.carries_conversation is one boolean, and it is the reason the one browser
front end in the pool that streams is a one-shot page. Part 18's slot-count finding
at a new boundary.
:::

## What Chromium's EventSource did

```
a clean end, left open for 7 s:
  3 requests, 3 errors, 6 messages
served as text/plain:
  0 messages, 1 request, readyState 2

```

- The Next.js page's onerror close is load-bearing
- Every reconnect is another generation

::: notes
Recorded in HeadlessChrome 148 through Playwright. Node 24's own EventSource did
exactly the same. A stream that ends cleanly is, to EventSource, a dropped
connection.
:::

# Three buffers

## Bytes, lines, events

- Bytes to text: a character can straddle reads
- Text to lines: a line can straddle reads
- Lines to events: a specification, not a split
- One switch per buffer, each measured alone

::: notes
receive.Receiver has decode, carry and grammar switches. The presets are the
hand-written reader, the reader that decodes each read, the one that fixes lines and
events but not decoding, Part 29's buffered parse, a line-splitting reader and the
grammar.
:::

## The demo every receiver passes

```
server pausing 50 ms: reads 385, 64, 60, 158
the frames it wrote:        385, 64, 60, 158
server not pausing:   one read of 667

```

- A local socket never cuts inside a frame
- Production re-chunks; the demo does not

::: notes
Recorded in Chromium. A model streaming tokens pauses between frames, so every read
is exactly one frame, and every naive reader delivers every frame.
:::

## Every cut position, not a sample

| Receiver | Frames, per yield | Damaged cuts |
|---|---|---|
| naive | 4 | 650 of 666 |
| decoded | 4 | 650 of 666 |
| undecoded | 4 | 4 of 666 |
| buffered | 4 | 0 of 666 |
| spec | 4 | 0 of 666 |

::: notes
A 667-byte body can be cut at 666 positions and receive.damage tries every one. The
four damaged positions for the undecoded reader are the four places a cut lands
inside a three-byte character. Fed one byte per read, the naive reader delivered
nothing at all.
:::

## A character split across two reads

```
Chromium, a body split at byte 404:
  reads             404, 197
  decode each read  2 replacement characters
  stream: true      0

```

- The bytes-to-text buffer, in a real browser
- TextDecoder has to be told the read is not the end

# The grammar

## What the standard says a reader does

- CR, LF or CRLF ends a line
- Several data lines join with a newline
- One space after the colon is removed, no more
- An event with no blank line at the end is dropped

::: notes
The event-stream format is defined by the HTML standard. A line starting with a
colon is a comment, and a byte order mark is stripped once.
:::

## A CRLF server, three readers

```
sse-starlette's default line ending, CRLF:
  Part 29's serve.parse     0 frames
  a line-splitting reader   4 frames
  the grammar               4 frames

```

- The forgiving parser split on two line feeds
- Part 29's own instrument, on this corpus

::: notes
Fifteen bodies in data/conformance.json are written the way real servers write them.
The second one that landed here is the Next.js lesson's encoding: several data lines
per event. That encoding is correct and loses nothing; a reader that splits on blank
lines leaves data: prefixes inside the text.
:::

## Three implementations nobody here wrote

```
Chromium 148 EventSource     15 of 15
Node 24 EventSource          15 of 15
the page's own TypeScript,
  run inside Chromium        15 of 15

```

- Agreement with fsllm.receive, stream by stream
- Neither language is the source of truth

::: notes
The TypeScript and Python receivers are held to the same file, every two-read cut of
every stream included. Python's splitlines treats ten characters as line ends where
the grammar treats three, so a line-splitting reader cuts a chunk holding an
unescaped line separator in two.
:::

# What reaches the screen

## The order a client asks

```
audited:      error, sources, chunk, done
this product: error, done, chunk, metadata

```

- The no-results reply: sources and done together
- Asked about sources first, the done is lost

::: notes
receive.ClientPolicy holds the order as data and receive.display replays a stream
through it. The audited client records the empty source list, continues to the next
frame, finds none, and renders nothing.
:::

## Recorded in Gradio 6.27

```
an answer, then the no-results reply:
  the page showed    ""
  the reply said     "No relevant information found."

```

- The previous answer was cleared
- The reply never appeared, and nothing said why

::: notes
The model predicted the screen would keep the previous answer, because the client
never produced output. That is true of a page that writes into a div, and Gradio
blanked the component instead. The prediction was wrong, and the recording is how we
know. Either way the reply is lost.
:::

## Three streams, two policies

| Stream | Audited client | This product |
|---|---|---|
| no results | nothing shown | complete |
| error after text | text erased | text kept |
| broke off | looks finished | interrupted |

::: notes
The audited client replaces a partial answer with the error text, and shows a stream
that broke off as finished because nothing on its screen waits for a done frame. In
Chromium a fetch body that broke off rejected with a network error, and one that
closed cleanly without a terminator did not, so a fetch reader can tell.
:::

## Re-rendering the whole answer

```
300 chunks of 4 characters, 180-char footer:
  the whole answer each time  234,600 chars
  as deltas                     1,380 chars

```

- The sum of every prefix: Part 13's quadratic
- Its done answer repairs Part 29's cached path

::: notes
One thing the audited client gets right: the done frame's answer replaces the text
accumulated from chunks, which repairs the cached path whose chunks lose every
newline.
:::

# The conversation

## A multi-turn window, a single-turn API

```
Part 10's five follow-ups, BM25 at k=5:
  the last turn alone       0 of 5
  every turn concatenated   5 of 5
  the authored rewrite      5 of 5

```

- The window is scrollback, not memory
- This product: the last two user turns

::: notes
The follow-ups are the ones Part 10 verified cannot be retrieved for on their own:
"How much is it?". The same shape as Part 10's finding that four of five retrieval
upgrades moved nothing. Joined, the router read "how much is it?" beside "how long is
the warranty" as an aggregate, so the router now classifies the last turn alone.
:::

## What an ordinary event does to it

| Design | Refresh | Restart | 2nd worker | 2nd device |
|---|---|---|---|---|
| digital twin | orphaned | kept | kept | lost |
| Chainlit chat | orphaned | lost | lost | lost |
| this product | kept | kept | kept | lost |

::: notes
frontend.survival computes the outcomes from where the turns live and where the key
to them lives. The audited Gradio app and the Next.js page hold no conversation, so
every cell is never.
:::

## Four uvicorn workers, a 5 s keep-alive

```
recorded, 3 conversations of 6 turns:
  0.5 s pauses:  0 of 15 later turns lost
  6.5 s pauses: 14 of 15, all 3 moved process

```

- A long pause opens a new connection
- Whether the chat remembers you: how fast you type

::: notes
The chance a conversation keeps reaching its history is one over the worker count,
once per pause longer than the keep-alive. Seven pauses with three long ones under
four workers: 0.0156.
:::

## The digital twin's session id

- One JSON file per conversation, keyed by an id
- The id lives in React state: a refresh orphans it
- Every session listed on an open endpoint
- "../backend/me" names a file outside the directory

::: notes
The session id from the request body is joined straight into a file path, so it is a
bearer credential and a path at once. frontend.escapes and frontend.valid_id.
:::

## The Chainlit chat's history budget

```
40,960 context - 38,912 reserved = 2,048
cut from the left: system prompt kept False
cut at a turn:     system prompt kept True

```

- Its trim keeps the last 2,048 tokens anywhere
- Part 05's rule: keep message zero, drop whole turns

# A history the client wrote

## Sign what the server said

```
as signed                  accepted
an assistant turn edited   refused
moved to another chat      refused
truncated to two turns     accepted

```

- HMAC over the id, position, role and text
- A bound in Part 28's sense, not a classifier

::: notes
A client can always forget. It cannot put words in the assistant's mouth. An invented
assistant turn and an added system turn are refused too, before retrieval runs.
:::

## What the bound costs

- A client-held history re-sends every turn
- Characters sent grow with the sum of prefixes
- Each assistant turn carries 64 characters more
- Any worker answers any turn; refresh loses nothing

# Citations

## Two identifiers for one document

```
in the text:   [arXiv:id], version included
in the frame:  PDF links, version stripped
joined as written        0 of 2
with the version cut     2 of 2

```

- The links come from a Python set
- 8 processes: 5 different first threes shown

::: notes
Set order is string-hash order, salted per process — the salt Part 30 measured
splitting canary assignments. The client shows the first three links.
:::

## This product, since v0.10

```
the prompt said: cite [doc_id#ordinal]
cited that way: 0 of 1 verified, coverage 0%
cited as [1]:   1 of 1 verified, coverage 100%

```

- /cite has always read numbered markers
- The fake path never cites, so nothing showed it

::: notes
Extracts are numbered now, with the numbers the metadata frame gives its sources, and
the done frame carries Part 10's verdict for every sentence: verified, misattributed,
unsupported, uncited or unchecked.
:::

## A marker cut by a chunk boundary

- Two markers in the answer
- Linked chunk by chunk, one of them is visible
- The page renders the accumulated text
- Which makes the re-render cost a real trade

# One answer, one bug report

## Ten fields a report needs

| Frames of | Fields | Feedback |
|---|---|---|
| audited stream | 1 of 10 | no |
| audited agentic | 2 of 10 | yes |
| digital twin | 1 of 10 | no |
| this product | 10 of 10 | yes |

::: notes
Run, release, arm, model, conversation, turn, sources, spans, time to first text,
cost. The agentic endpoint returns the trace id its feedback endpoint requires, and
it does not stream, so the Gradio app can never submit feedback about an answer it
showed.
:::

## Release and arm on every turn

- A conversation that crossed a deploy is visible
- Without it, turn three reads as a changed mind
- Arm by conversation, Part 30's salted digest
- By request: two in five split at a 5% canary

# TypeScript, cashed

## Declined five times, needed once

```
typescript 7.0.2     2 packages     30.4 MB
chainlit 2.12.0    123 dists       115.4 MB
gradio 6.27.0       48 dists       238.2 MB

```

- A browser has no Python to translate
- Gradio runs with `uv run --with`, not as an extra

::: notes
Declined in Parts 20, 21, 26, 29 and 30. Admitting Gradio to CI would make no check
real, because what it does that matters happens in a browser and CI runs none.
:::

## How the TypeScript is graded

- `node --test` strips the types: nothing installed
- The same conformance.json as the Python receiver
- Strict type check; compiled output committed
- CI rebuilds, and fails on a stale dist/

## The product, end to end

```
terminal  2 turns complete, 2 signed turns back
browser   2 turns back after a reload
          an edited assistant turn: HTTP 400
gradio    2 messages back after a reload

```

- All three against one API, on the fake path
- The follow-up now carries five sources

::: notes
Recorded by data/measure.py --product into data/product.json. The page showed each
turn's release, run, arm and time to first text, and reported no script errors. The
forged history was refused before retrieval ran, so it is a status and not a frame. The
first two recordings' follow-ups came back with no sources.
:::

# What running it found

## Seven defects the suite did not

- A recorded encoder met a new question: a 500
- Citation labels wrong for twenty-one versions
- A follow-up: its last line alone, then misrouted
- DATA30 resolved to this part, a 21st time
- A closure over a loop variable in the REPL
- A 200 on every mid-stream failure

::: notes
A recording makes a measurement reproducible; it does not make a product. Running
v0.30's commands against the wrong path before re-pointing it found the banner's
release line dropping its gate count without a word.
:::

## Known gaps

- No real model in any end-to-end recording
- Chromium is the only browser
- No accounts: a second device loses the chat
- No proxy between the API and the page
