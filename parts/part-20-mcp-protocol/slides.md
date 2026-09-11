% Part 20 — MCP from the protocol up
% Fullstack LLM Engineering

# The third boundary

## Part 17 and Part 18 were inside one process

- Part 17: your Python → a runtime's JSON
- Part 18: a supervisor → a worker
- **Part 20: your process → somebody else's**
- three things change, one gets discussed

::: notes
The schema is transported rather than derived. The transport is versioned. The
far end is a program you did not write, so every failure arrives as data.
:::

## What a process changes

- the **derivation** happened on another machine
- the **transport** has a date on it
- the far end is **not your code**
- so a traceback becomes a frame

# Why we write it, not import it

## 28 wheels, 32 MB, no inference runtime

- strictly smaller than the `langgraph` extra
- only one of the three exclusion reasons applies
- and it is still not the main line

::: notes
The three reasons: an inference runtime, `uv sync --all-extras` in CI, a clean
`import fsllm`. Only the third applies, and a lazy import settles it.
:::

## A library is one reading of a spec

- `pip install mcp` teaches you an API
- it does not show you the frames
- or what your client did to the schema
- ~350 lines of stdlib shows both
- the free path here is the **better** path

## The SDK is an extra CI installs

- same bargain as `langgraph` in Part 16
- it makes `conformance` a check, not a claim
- nine scenarios, every push
- it already caught us — last slide

# Four shapes and one rule

## The rule everybody skips

```
response_str = self.stdout.readline().strip()
response = json.loads(response_str)
return response.get("result", {})

```

- no `id` check anywhere
- a notification has no `id` at all
- so it is a line that answers nothing

## One log line, and it never recovers

| client | answers misplaced |
|---|---|
| matches on `id` | 0 |
| reads one line | 1, then all |

::: notes
`result.get("tools", [])` on a notification is `[]` — "this server has no
tools". Every frame well formed, nothing raises.
:::

# Two revisions, as subtraction

## Seven fields differ

| field | 2025-11-25 | 2026-07-28 |
|---|---|---|
| handshake | 2 methods | none |
| `_meta` | no | required |
| session | `Mcp-Session-Id` | none |
| discovery | none | `server/discover` |
| missing res. | `-32002` | `-32602` |

## Two frames become zero

- paid on **every new connection**
- stateless deployment: that is every request
- version moves into `_meta` per request
- your server can still be stateful
- mint a handle, pass it as an argument

## The one that does not announce itself

- `-32002` → `-32602` for a missing resource
- no new failure, no new error
- a client matching the literal **stops recognising**
- falls through to the bare `raise`
- we name the constant `RESOURCE_NOT_FOUND_2025`

# Crossing the revisions

## Five cells

| client | server | result |
|---|---|---|
| 2025 | 2026 | refused, loud |
| 2026 | 2025 strict | refused |
| 2026 | 2025 lax | **works** |

## The safe direction is the one that fails

- old → new: `-32022`, first frame, both versions named
- fault class `protocol`, so no retry touches it
- new → lax old: `_meta` is an extension point
- an unknown key is not an error
- the client believes it negotiated

# Three boundaries

## Only the middle one keeps everything

- **derive** — function → `inputSchema`
- **transport** — schema → frames → schema
- **adapt** — schema → provider tool block
- stage 2 is lossless on 6 of 6 tools
- that is the control, not a footnote

## What the SDK derived from 3 docstrings

| what | result |
|---|---|
| docstring leaked | 3 of 3 |
| arg descriptions | **0** |
| titles from names | 4 |
| `additionalProperties` | open, 3 of 3 |

::: notes
`goal_id` arrives carrying `"Goal Id"`. Part 17 found strands inventing
`"Parameter goal_id"`. The audited client invents it a third time.
:::

# The instrument was wrong

## Three dialects, four columns

| dialect | present | faithful | unfaith. |
|---|---|---|---|
| passthrough | 16 | 13 | 3 |
| trimmed | 16 | **16** | **0** |
| rebuilt | **22** | 18 | 4 |

## The best score is the worst adapter

- Part 17's `fidelity` counts **presence**
- right where a runtime can only drop
- a client adapter can **manufacture**
- it fills the fields it is scored on
- `faithfulness` counts **equality** instead

::: notes
Same family as an nDCG whose ideal comes from the retrieved list: a metric that
cannot fall. The gap between the columns is what a presence audit reports as 0.
:::

## And what it does to `list[str]`

```
{"type": "array", "description": "Steps"}

```

- keeping `type` + `description` drops `items`
- not a vaguer schema — an **invalid** one
- a provider refuses the tool block outright

# What a result loses

## Part 13's seven fields, across a process

| field | how it crosses |
|---|---|
| `name`, `arguments` | caller knew |
| `content` | `content[].text` |
| `ok` | `isError` |
| `error` | **prose only** |
| `truncated`, `elapsed_s` | **absent** |

## You lose a fault classifier

```
unknown tool  ok=True isError=True
tool raised   ok=True isError=True

```

- identical frame, opposite remedies
- `classify_fault` reads `error`: one boolean here
- so it becomes a substring match on prose
- Part 14 scored that at 4 of 8

# The prefix is somebody else's fleet

## Stable in one process, not in two

| what | stable | 10 calls |
|---|---|---|
| sorted, 2 instances | yes | 0.215x |
| unsorted, 1 instance | yes | — |
| unsorted, 2 instances | **no** | 1.250x |

## Statelessness makes two the normal case

- no session → no sticky routing
- a dict keeps insertion order, so 1 call proves nothing
- Part 13 priced an unstable prefix at 1.24x
- the number survives; **who decides it** changed
- `ttlMs` / `cacheScope` state it now — and disagree

::: notes
Reference SDK ships ttlMs=0 (never cache, forgoes the saving). The audited
stdlib server ships 60s public. Neither is wrong.
:::

# Checking our reading

## 9 of 9, and it started at 7

- scenarios are **data**, neither side wrote them
- four of the nine are **refusals**
- agreeing on the happy path is not agreeing
- we missed `structuredContent` (SEP-2106)
- the check found it, not a reader

## What this leaves

- the transport is lossless; **the adapters are not**
- a presence check prefers the adapter that invents
- a process boundary costs you an instrument
- Part 21 ships a server; this one was the protocol
