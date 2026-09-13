# Exercise 31 — one API, three front ends

Twenty-five functions in `starter.py`, graded by the checks in `test_exercise.py`.

```bash
make grade PART=part-31-user-facing
```

Nothing here needs a model, a browser, a key or a network. The grader's one file
is the part's own conformance corpus, `data/conformance.json`: fifteen stream
bodies written the way real servers write them, with what the event-stream grammar
dispatches for each. The Python library and the TypeScript front end in
`capstone/web/` are held to the same file, so your receiver is the fourth reader
of it — after `fsllm.receive`, the page, and (in the recordings) Chromium's and
Node's own `EventSource`.

---

## Group one — the receiver

`decode_reads` · `lines_of` · `field_of` · `receive` · `payloads` · `kind_of` ·
`damaged_cuts` · `ending`

A front end is never handed a body. It is handed **reads**, cut wherever the
network, a proxy and the operating system liked, and it turns them into events in
three steps. Each has a naive version that passes every test against a local
server, because a local socket delivers each `yield` as its own read.

- **Bytes to text.** A character can straddle two reads. `decode_reads` uses an
  incremental decoder.
- **Text to lines.** A line can straddle two reads, and a `\r` at the end of one
  read may be half of a `\r\n`. `lines_of` carries the remainder.
- **Lines to events.** `field_of` and `receive` are the WHATWG algorithm: one
  space after the colon and no more, a comment starts with a colon, an event with
  no data dispatches nothing, and an event that never reaches its blank line is
  discarded rather than delivered.

`damaged_cuts` is the instrument that finds the naive versions: it tries **every**
position a body can be cut at, which for the corpus's `clean` stream is 666 of
them. The grader hands it a naive reader and expects it damaged at more than half.

`ending` separates `cut` from `silent`. Both have the same frames; only the
transport knows whether the connection broke.

## Group two — the screen and the transport

`show` · `rerendered` · `obstacles`

What reaches the screen is a third decision after the transport and the grammar:
the order a client asks what a frame is. The audited Gradio client asks whether a
frame carries `sources` before it asks whether it is `done`, and its own server's
"nothing found" reply is one frame carrying both. `show` replays frames through
either policy; the grader checks both against all fifteen streams.

`rerendered` prices the other thing that client does: re-sending the whole answer
and a sources block on every chunk, which is the sum of every prefix.

`obstacles` is why the browser page cannot use `EventSource`: it sends a GET with
no body, and this product's endpoint takes a conversation in a POST.

## Group three — the conversation

`survives` · `same_worker` · `query_for` · `sign` · `refused` · `escapes` ·
`left_cut` · `whole_turn_cut`

- **`survives`** computes what a refresh, a restart, a second worker and a second
  device do to a conversation from two facts: where its turns live and where the
  key to them lives. `orphaned` means the turns are still on the server and
  nothing can reach them again.
- **`same_worker`** is a history held in one process under several workers: each
  pause longer than the keep-alive opens a new connection that may reach any
  worker. The recording in `data/workers.json` has the real thing.
- **`query_for`** is what a follow-up sends to retrieval. On Part 10's five
  follow-ups, the last turn alone finds the answer in none, and every turn
  concatenated finds it in all five.
- **`sign`** and **`refused`** make a client-held history safe to accept: an
  assistant turn this server did not sign — edited, moved, invented — is refused.
  A user's own words are not checked, and a truncated history is not refused: a
  client can always forget, and cannot put words in the assistant's mouth.
- **`escapes`** is the audited digital twin's `MEMORY_DIR / f"{session_id}.json"`
  with the session id taken from the request body.
- **`left_cut`** is the audited Qwen3 chat's `trim_input_tensor` applied to a
  conversation: a token count from the left, which removes the system prompt first
  and cuts through a message. **`whole_turn_cut`** is Part 05's rule instead.

## Group four — citations and the report

`markers` · `resolve` · `straddles` · `trail` · `arms` · `report`

- **`markers`** reads both citation styles. `[n]` points into the sources a
  metadata frame numbered; `[arXiv:id]` names a document and trusts the reader to
  find it.
- **`resolve`** is what a renderer needs: which numbers resolve, which markers
  dangle, which sources nothing cites.
- **`straddles`** is why a renderer works on the accumulated text: a chunk boundary
  cuts `[` from `1]` routinely, and a chunk-by-chunk linkifier misses the marker.
- **`trail`** reads a conversation's releases off its metadata frames, which is the
  only way to see a conversation that crossed a deploy.
- **`arms`** is Part 30's salted digest, applied per conversation rather than per
  request, so every turn is answered by the same release.
- **`report`** counts what one answer's frames can tell a bug report. A span
  carried inside each source object counts — which is why the keys inside sources
  are part of the census.
