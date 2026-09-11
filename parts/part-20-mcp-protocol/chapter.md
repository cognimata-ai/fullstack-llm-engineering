# Part 20 — MCP from the protocol up

Part 17 handed eight runtimes the same three Python functions and got eight
different tool contracts back. Part 18 handed a worker a nine-field delegation
packet and watched seven of the fields fall off a prose boundary. Both of those
boundaries are inside one process. This one is not, and that changes three
things at once — only the first of which anybody discusses.

The schema is **transported** rather than derived, so the derivation happened on
somebody else's machine and you never saw the function it came from. The
transport is **versioned**, so the same call means different things on two
dates. And the thing at the far end is a **program you did not write**, so every
failure arrives as data rather than as a traceback.

MCP is the standard that made all three normal. It is also, by the time you read
this, a standard that has changed shape: the `2026-07-28` revision removes the
protocol-level session that every prior version was built around. Six
Specification Enhancement Proposals delete the `initialize` handshake, delete
the `Mcp-Session-Id` header, move the protocol version into per-request
metadata, add a caching contract to list results, and change the error code for
a missing resource.

This part builds the protocol from the frame up, in both revisions, in the
standard library, and then measures the two things nobody measures: what crosses
a process boundary, and what the adapters on its ends do to what crosses.

## Why stdlib, and why the SDK is here anyway

The `mcp` package is 28 wheels and 32 MB — measured, and strictly smaller than
the `langgraph` extra this repository already admits. It brings no inference
runtime. By the three reasons that exclude `docling`, `fastembed` and five agent
frameworks, only one applies: `import fsllm` must stay free of it, and a lazy
import behind `available()` settles that.

So it could be a dependency. It is not the main line anyway, and the reason is
not frugality. **The subject of this part is a published specification, and a
library is one reading of it.** If you `pip install mcp` and decorate three
functions, you learn an API. You do not see the frames, you do not see what the
handshake cost, and you certainly do not see what your client did to the schema
on the way to a model — because that happened inside somebody's `for` loop.

The whole protocol is about 350 lines of standard library. Writing it is not a
teaching simplification; it is the only way the rest of this chapter is
measurable. Every number in it — the frame counts, the byte counts, the fault
classes, the three-stage crossing — comes from objects this repository can take
apart. None of that is reachable through a decorator.

It is also, on this topic, the *better* path in the sense the table of contents
means: the free path here is not a degraded version of the paid one. There is no
paid one. A protocol has no inference in it.

The SDK is admitted as an **optional extra that CI installs**, on exactly the
`langgraph` bargain. It makes the conformance check real. We claim to implement
`2026-07-28`; the reference implementation also claims to; the two are compared
on nine scenarios on every push. That check has already earned its place —
see the last section.

## Four shapes and one rule

JSON-RPC 2.0 is a request, a notification, a success response and an error
response. Four shapes, and one rule that binds them: a response carries the
`id` of the request it answers.

The rule is the part everybody skips. The audited stdio client in this
curriculum's source pool writes a request, calls `readline()`, and returns
whatever came back:

```
response_str = self.process.stdout.readline().strip()
response = json.loads(response_str)
return response.get("result", {})
```

That works until a server emits a notification — a log line, a progress update,
a changed tool list — which it may do at any moment. A notification has no `id`,
because nothing answers it. So it is a line that is not an answer, and from the
moment it arrives every response belongs to the previous question.

Not with an exception. `result.get("tools", [])` on a log notification is `[]`,
which reads as *this server has no tools*. Every frame is well formed, every
response carries a `result`, and nothing anywhere raises. `fsllm.mcp.Client`
takes a `correlate` flag so the failure is demonstrable rather than described:

| client | answers misplaced |
|---|---|
| matches on `id` | 0 |
| reads one line | 1, then all |

## Two revisions, as subtraction

`fsllm.mcp.Envelope` is what a revision *requires*, written as data. Neither the
server nor the client branches on a version string anywhere else, so "what
changed" is a subtraction rather than a paragraph.

| field | 2025-11-25 | 2026-07-28 |
|---|---|---|
| handshake | 2 methods | none |
| `_meta` required | no | yes |
| session header | `Mcp-Session-Id` | none |
| discovery | none | `server/discover` |
| missing resource | `-32002` | `-32602` |

Seven fields differ; five fit a page. The two omitted are `resultType` and the
cache hints, both of which arrive in `2026-07-28`.

The first row is the headline and it is a number: **two frames become zero.**
A `2025-11-25` client sends an `initialize` request and an `initialized`
notification before it may ask anything at all. A `2026-07-28` client sends
nothing, and puts the protocol version, the client capabilities and the client
identity into a `_meta` object on every single request instead.

That is not a saving on one conversation. It is paid on every new connection,
and the deployment this revision exists to enable — no sticky routing, no shared
session store, any instance answers any request — has a new connection rather
often.

Statelessness at the protocol layer does not mean your server cannot remember
anything. The recommended pattern is the one HTTP APIs have always used: mint an
explicit handle from one tool call and let the model pass it back as an ordinary
argument. That makes the state visible to the model instead of hiding it in
transport metadata, which is a better place for it anyway.

### The change that does not announce itself

Six of those seven differences are loud. A handshake that is refused, a `_meta`
that is required, a method that does not exist — all of them produce an error
frame with a code in it, and a client that handles errors at all will notice.

The seventh does not. SEP-2164 replaces the MCP-custom `-32002` for a missing
resource with the standard `-32602`, *Invalid Params*. Nothing about that
produces a new failure. A client matching on the literal `-32002` does not begin
to error the day its server upgrades — it begins to **not recognise**, and falls
through to whatever its unknown-error branch does. In every client in this
curriculum's source pool, that branch is a bare `raise` of a formatted string.

`fsllm.mcp` keeps the old code under the name `RESOURCE_NOT_FOUND_2025`, because
a constant called `RESOURCE_NOT_FOUND` that is only true before July 2026 is a
trap with good intentions. Naming the revision in the constant is cheaper than
remembering which one you meant.

### Discovery is useful and is not a gate

The handshake used to do two jobs: agree a protocol version, and tell the client
what the server could do. `2026-07-28` splits them. The version rides on every
request; the capabilities are available from `server/discover`, which a client
may call and is not required to.

That distinction is easy to lose and worth keeping. A client can send
`tools/list` as its first frame, because that request already carries everything
the server needs to interpret it. Discovery buys you the capability map and the
cache hints up front; it does not buy you permission, and treating it as a
mandatory first step reintroduces exactly the round trip the revision removed.

Elicitation — a server asking the user something mid-call — survives the change
in a shape worth knowing about. Rather than holding a stream open, the server
returns an `InputRequiredResult` carrying an opaque `requestState`, the client
collects the answers, and the client **re-issues the original call** with both.
Any instance can pick up the retry, because everything needed is in the payload.
It is the same idea as minting a basket id: state made explicit and passed
around, rather than pinned to a connection.

## The cell that should worry you

Cross a client of each revision with a server of each, and there are five cells,
because a `2025-11-25` server has a choice the specification leaves it: whether
to enforce the handshake at all.

| client | server | result |
|---|---|---|
| 2025 | 2025 | works |
| 2026 | 2026 | works |
| 2025 | 2026 | refused, loud |
| 2026 | 2025 strict | refused |
| 2026 | 2025 lax | **works** |

The old client meeting the new server is refused at its very first frame, with
`-32022` and a message naming both versions. Our fault classifier calls that
`protocol`, so no retry ladder touches it — correctly, because the fix is not a
retry and not a repaired argument, it is a different client.

The last row is the one to think about. `_meta` is an extension point, and an
unknown key is not an error. So a `2026-07-28` client announces its protocol
version to a server that has never heard of the field, the server ignores it,
and the call **succeeds**. The client believes it negotiated. Nothing negotiated
anything.

One direction fails safely. The other succeeds unsafely, and only the second
kind reaches production.

## Three boundaries, and the one that keeps everything

A tool crosses three boundaries between the Python you wrote and the model that
calls it. Naming them separately is the method, because *"does MCP lose
anything"* has no answer — MCP is only the middle one.

1. **derive** — a function becomes an `inputSchema` on the server.
2. **transport** — that schema becomes JSON-RPC frames, and back.
3. **adapt** — the client turns the received schema into a provider tool block.

Stage 2 keeps everything. On this part's six tools, from two independent
implementations, `wire_survives` finds no field changed. That result is boring
and it is the control: every number below subtracts from it, so *"MCP loses your
schema"* and *"your client loses your schema"* stop being the same sentence.

Stage 1 is the boundary Part 17 measured, now happening on a machine you do not
own. Handed the same three probe functions with the same Google-style
docstrings, the reference SDK:

| what | result |
|---|---|
| docstring leaked | 3 of 3 tools |
| argument descriptions | **0** |
| titles from names | 4 |
| `additionalProperties` | open, 3 of 3 |

Zero argument descriptions. What each argument gets instead is a `title`
generated from its own name, so `goal_id` arrives carrying the string
`"Goal Id"`.

Part 17 found `strands` inventing `"Parameter goal_id"` at a different boundary
and called it *present, useless, and passing every automated check for
presence*. The audited stdio client independently invents the same thing at a
third boundary, from `prop_name.replace('_', ' ').title()`. Three
implementations, three boundaries, one useless string.

## Presence is the wrong instrument here

Stage 3 is where the losses are, and it is the stage nobody audits, because a
client adapter is a function somebody wrote in an afternoon to get a demo
working. Here are three dialects over the SDK's own published schemas —
`passthrough` sends the schema unchanged, `trimmed` cuts only the leaked
docstring, and `rebuilt` reconstructs each parameter from `type` and
`description`:

| dialect | present | faithful | unfaithful | invented |
|---|---|---|---|---|
| passthrough | 16 | 13 | 3 | 0 |
| trimmed | 16 | **16** | **0** | 0 |
| rebuilt | **22** | 18 | 4 | 7 |

**The adapter that scores highest is the worst one.**

`fsllm.contract.fidelity` is Part 17's function and it counts a claim as kept
when the delivered contract still makes one. At Part 17's boundary that was
right: a runtime deriving a schema from your docstring either carries a
description or drops it, so presence and correctness move together.

A client adapter breaks that, because it can *manufacture*. `rebuilt` fills
every empty description with the parameter's own name in title case, and closes
a schema the server left open, so it fills the fields it is scored on with
values nobody wrote. Presence then ranks it above the adapter that changes
nothing at all.

An instrument that prefers the worst adapter is not strict. It is broken, in the
same family as Part 11's nDCG whose ideal came from the retrieved list and so
rewarded returning less. The fix is one function, `faithfulness`, on the same
denominator: how many authored claims arrived **equal**, not merely present.
The gap between the two columns — `unfaithful` — is what a presence-only audit
reports as zero.

This is the honest answer to whether Part 17's instruments transfer. `Loss`,
`Fidelity`, `dropped`, `leaks` and `invented` transfer unchanged and are
reused, literally, as the same types. `on_incomplete` does not: it measures what
a runtime does with a docstring that is missing an `Args:` block, and a server
publishing hand-written JSON has no docstring to be missing anything. And one
new instrument was needed, which is the useful part of checking rather than
assuming.

What `rebuilt` does to `list[str]` is worth its own sentence. Keeping only
`type` and `description` drops `items`, so the parameter arrives as a bare
`array`. That is not a vaguer schema — a provider function schema *requires*
`items` on an array, so the tool block that gets built cannot be sent at all.

## What a result loses by leaving the process

Part 13's `ToolResult` records seven things about a tool that ran. Across a
process:

| field | how it crosses |
|---|---|
| `name`, `arguments` | caller already knew |
| `content` | `content[].text` |
| `ok` | `isError` |
| `error` | **prose only** |
| `truncated`, `elapsed_s` | **absent** |

Two absent. And `error` — the field Part 15's `classify_fault` reads to decide
whether a failure may be retried — arrives only as English text inside the
result content.

That is not a shrug, it is a regression with a name. A local registry gives
`classify_fault` a short string with four distinguishable values. MCP gives it
one boolean and a sentence. So porting Part 15's fault classifier across this
boundary turns it back into a substring match against prose — the exact
construction Part 14 measured at 4 of 8 against eight labelled critiques.

Underneath it is a collapse you cannot undo from the response alone. A tool that
does not exist and a tool that raised are the **identical frame**:

```
unknown tool  ok=True isError=True keys=[content,isError]
tool raised   ok=True isError=True keys=[content,isError]
```

One can never be fixed by a retry and the other sometimes can. *"Stop
registering this tool"* and *"repair these arguments"* are one signal here.

Note also that `tools/call` has two failure channels at all: a JSON-RPC `error`
means the call could not be made, and `isError: true` means it was made and the
tool raised. Both audited clients read only the first, so a tool that fails
every time reads as a tool that answers every time.

## The prefix is somebody else's fleet

Part 13 priced a tool prefix: stable and cached, 0.76x of no cache; unstable,
**1.24x** — everything written at a premium, nothing ever read, no error and no
symptom but a hit rate nobody checks.

Over MCP that prefix is another program's output. `2026-07-28` is the first
revision where the server *states* whether you may cache it, through `ttlMs` and
`cacheScope` (SEP-2549, modelled on HTTP `Cache-Control`). The reference SDK
ships `ttlMs=0` — never cache, the safe default, and the one that forgoes the
saving. The audited stdlib server ships sixty seconds, public. Neither is wrong
and they disagree, which is why it belongs in a column rather than an
assumption.

The stability half has a twist this part found and Part 13 could not have. Ask
one server instance for its tools twice and an unsorted list is perfectly
stable — a dict preserves insertion order. Ask two instances, registered in
different orders, and it is not:

| what | stable | over 10 calls |
|---|---|---|
| sorted, 2 instances | yes | 0.215x |
| unsorted, 1 instance | yes | — |
| unsorted, 2 instances | **no** | 1.250x |

**Statelessness is what makes hitting two instances the normal case.** No
session means no sticky routing; that is the entire point of the revision. So
prefix stability stops being a property of your process and becomes a property
of somebody else's fleet, and a single-process test can never see it.

## Checking our reading against the reference one

We implemented a specification. So did the people who wrote the SDK. Comparing
the two is Part 16's move — build the same thing in both runtimes from a
description neither of them wrote — and the description here is `scenarios.json`,
nine scenarios of which **four are refusals**.

The refusals are the half that matters. Two implementations agreeing on every
well-formed request agree about a happy path, not about a protocol. So the
scenarios include a request with no `_meta`, a request announcing a version from
2019, an unknown method, and an unknown tool.

Conformance is **9 of 9**. It did not start there. The first run scored 7 of 9,
and the two disagreements were the same one: the SDK returns `structuredContent`
alongside the text on a successful call and our server did not. SEP-2106 lifts
`outputSchema` to full JSON Schema 2020-12 and lets `structuredContent` be any
JSON value, so a `2026-07-28` server returns its result twice — once as text for
the model, once as data for the client. We had read the prose and missed the
consequence.

That is the entire argument for admitting the SDK to CI, and it paid for itself
inside one afternoon. A release that changes these semantics now fails the
build instead of quietly invalidating this chapter.

## Reading the whole thing at three altitudes

The exercise for this part is the same server seen from three heights, and the
heights are chosen so that each one can only be understood from inside.

From the **frame**, the interesting object is the `id`, and the only way to see
why it matters is to be handed a line that is not your answer and decide what to
do with it. Reading about correlation does not produce the instinct; writing
`read_line` does.

From the **server**, the interesting object is the refusal. What does a revision
require, what code says so, and — the question that takes a minute of thought —
in what *order* do you check? An `initialize` arriving at a stateless server can
be refused for having no `_meta`, which is true, or for being a handshake the
revision removed, which is useful. The reference SDK answers the second. Both
are correct and only one tells the reader that a client from a different year
has turned up.

From the **adapter**, the interesting object is the thing that was added. Losses
are easy to think about because subtraction is easy to think about. Inventions
are not, and the reason `invented` is measured against what the *server*
published rather than against what the author wrote is that scoring both against
the author makes them cancel: a description the author wrote and the server
dropped, plus a different one the client put back, reads as no change at all.

## What this leaves

Three findings need no model, no network and no vendor, and a checkpoint cannot
move any of them.

**The transport is lossless and the adapters are not.** Everybody audits the
protocol. Nobody audits the two functions that convert into and out of it, and
that is where a `list[str]` loses the `items` that makes it sendable.

**A presence check prefers the adapter that invents.** The instrument that was
correct one boundary ago ranks the worst dialect first here, because this
boundary can manufacture and Part 17's could only drop.

**A process boundary costs you a fault classifier.** Not a feature — an
instrument. Two of Part 13's seven result fields have no slot at all, and the
one that Part 15's whole detector stack reads arrives as a sentence.

What this part deliberately does not do is ship a server. Publishing to a
registry, `server.json`, skills and plugins are Part 21, which is the shipping
extension. Memory is Parts 22 and 23. This one is the protocol, and the protocol
turned out to have enough in it.
