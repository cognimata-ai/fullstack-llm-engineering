# Exercise 20 — the same server, from three altitudes

Twelve functions in `starter.py`, in three groups. Not one of them needs a
model, a key, a network or the `mcp` package, and that is a property of the
subject rather than a limitation of the exercise: a protocol is a published
document with a date on it, so what it requires, what it refuses and what it
cannot carry are all decidable from the frames.

```bash
make grade PART=part-20-mcp-protocol   # 70 checks, red until you fill them in
```

`fixtures.py` holds the records, the two given helpers (`to_tool`,
`first_paragraph`) and the committed recordings — what the reference MCP SDK
actually published for three real Python functions, captured over stdio. Read it
first. Nothing in it is the exercise.

## Altitude one — the frame

`build_request`, `handshake_frames`, `read_line`, `classify_fault`.

JSON-RPC 2.0 is four shapes and one correlation rule. The rule is the `id`, and
the audited stdio client in this curriculum's source pool does not implement it:
it writes a request, calls `readline()`, and returns whatever arrived.

That is fine until a server emits a notification — a log line, progress, a
changed tool list — which it may do at any moment. A notification has no `id`,
so it is a line that answers nothing, and from then on every answer belongs to
the previous question. Permanently, with every frame well-formed and every
response still carrying `result`. `read_line` is where you decide not to have
that bug.

The other half of this altitude is the revision. Under `2025-11-25` a client
announces its protocol version **once**, at a handshake; under `2026-07-28` there
is no handshake and it announces it on **every request**, in `_meta`. Two frames
become zero, paid on every new connection — which on a serverless deployment is
every request.

## Altitude two — the server

`check_envelope`, `answer_tools_call`, `failure_channel`, `retryable`.

Now stand on the other side. What does a revision *require* of a request that
arrives, and what do you do when it is not met?

One ordering in `check_envelope` is worth the thought, and it is not arbitrary:
an `initialize` arriving at a `2026-07-28` server should be refused as
`UNSUPPORTED_PROTOCOL_VERSION`, not as a missing `_meta`. Both are true. Only
one tells the reader that what arrived is a client from a different year — and
it is what the reference SDK does.

Then the part that costs. A `tools/call` has **two** failure channels. A
JSON-RPC `error` says the call could not be made; an `isError: true` result says
it was made and the tool raised. Both audited clients read only the first, so a
tool that fails every time reads as a tool that answers every time.

And inside the second channel, a collapse you cannot undo: an unknown tool and a
tool that raised are the *identical frame*. One can never be fixed by a retry
and the other sometimes can. `retryable` says no to both, and that is the
honest answer rather than a simplification — telling them apart means matching
substrings against a sentence a server author wrote for a human, which Part 14
measured at 4 of 8 on eight labelled critiques.

## Altitude three — the adapter

`to_tool_block`, `dropped`, `invented`, `crossing`.

A tool crosses three boundaries between your Python and a model: the server
derives a schema, the wire carries it, the client turns it into a provider tool
block. The wire is lossless. The other two are not, and the third is the one
nobody audits.

`to_tool_block` is the good adapter — four lines, and it changes one thing.
Then `dropped` and `invented` measure what a *bad* one does to the same tool.
Note that they have different denominators: a description the author wrote and
the server dropped is a **loss**, and the client putting a different one back is
an **invention**, so inventions are scored against what the server published.
Score both against the author and they cancel.

`crossing` is the last one and the one the group exists for. It counts how many
authored claims arrived **equal** to what was authored, not merely *present* —
because a client adapter can manufacture a description from a parameter's own
name, and `goal_id` arriving as `"Goal Id"` passes every automated check for
presence. Part 17 scored presence at a boundary where nothing invented anything
and was right to. Here, a presence check ranks the adapter that rebuilds every
parameter from scratch **above** the one that changes nothing.

An instrument that prefers the worst adapter is not strict. It is broken, and
the last check in the grader is the one that says so.
