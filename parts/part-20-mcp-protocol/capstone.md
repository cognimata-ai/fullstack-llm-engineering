# Capstone v0.20 — the tools can come from somewhere else now

Everything since v0.13 has registered tools written in `app.py`, where the
schema is derived from a Python signature a few lines away and a failure arrives
as a `ToolResult` with an `ok` boolean and a classifiable `error` string.

v0.20 puts a process between the product and its tools, and measures what that
costs. Six commands, **none of which needs a model, a network, or the `mcp`
package** — the recordings in `data/` are what make the whole increment run
offline, and the protocol itself is implemented in the standard library.

```
/mcp        what a server on the other side of a process publishes
/frames     one tool call on the wire, under both protocol revisions
/revision   a client and a server that disagree about the year
/adapt      what three client dialects do to the same published schema
/cross      presence and faithfulness, disagreeing about which adapter is best
/prefix     somebody else's tools/list, priced as a cached prompt prefix
```

## The banner line

```
mcp: 3 tools published; the wire keeps all of it, a rebuilding client
delivers up to 2 claims nobody wrote, and 2 of Part 13's result fields
have no slot (truncated, elapsed_s).
```

On the banner rather than behind a command, for the same reason v0.17's
`survive` line and v0.19's `headroom` line are: it costs nothing to compute, it
is a property of the boundary rather than of a run, and a team that has not seen
it will import a server's tools and never ask what arrived.

## What changed, and why

**`/mcp` — the crossing exists now.** The three tools are published over MCP and
read back by a client, through real `encode`/`decode` in both directions. The
table it prints is the one a local registry never needed: of the seven things
`fsllm.agent.ToolResult` records about a tool that ran, two arrive as fields,
two the caller already knew, **two are absent**, and one — `error` — arrives
only as English prose inside the result content.

That last row is not a shrug. `fsllm.govern.classify_fault` reads
`ToolResult.error` to decide whether a failure may be retried. Across this
boundary it has one boolean and a sentence, so an unknown tool (which no retry
can fix) and a bad argument (which a repair might) are the identical frame.
Telling them apart means matching substrings against prose a server author wrote
for a human, which v0.14 measured at 4 of 8 on eight labelled critiques.

**`/frames` — the handshake is a cost, not plumbing.** `2025-11-25` spends two
frames before it may ask anything; `2026-07-28` spends none and carries the
protocol version in `_meta` on every request instead. Paid per connection —
which on a stateless deployment is per request.

**`/revision` — five cells, and the safe one fails.** An old client meeting a new
server is refused at its first frame with both versions named and a `protocol`
fault class, so no retry ladder touches it. A new client meeting a *lax* old
server **succeeds**: `_meta` is an extension point, an unknown key is not an
error, and the version the client announced is read by nobody. One direction
fails safely; the other succeeds unsafely, and only the second reaches
production.

**`/adapt` — the wire keeps everything; the client does not.** Three dialects
over the reference SDK's own published schemas:

| dialect | description | `steps` | closed |
|---|---|---|---|
| passthrough | 262 chars, `Args:` present | `items` kept | no |
| trimmed | 61 chars, clean | `items` kept | no |
| rebuilt | 61 chars, clean | **`items` gone** | **yes** |

An array with no `items` is not a vaguer schema. A provider function schema
requires it, so the tool block cannot be sent at all.

**`/cross` — the instrument v0.17 shipped is the wrong one here.**

| dialect | present | faithful | unfaithful | invented |
|---|---|---|---|---|
| passthrough | 16 | 13 | 3 | 0 |
| trimmed | 16 | **16** | **0** | 0 |
| rebuilt | **22** | 18 | 4 | 7 |

`rebuilt` scores highest on presence and is the worst of the three. v0.17's
`fidelity` counts a claim as kept when the delivered contract still makes one,
which is correct at a boundary where nothing invents anything — a runtime
deriving a schema from your docstring either carries a description or drops it.
A client adapter can *manufacture* one, and `goal_id` arriving as `"Goal Id"`
passes every automated check for presence. The gap between the two columns is
what a presence-only audit reports as zero.

**`/prefix` — the prefix is somebody else's deployment now.**

```
sorted, one instance     stable
sorted, two instances    stable
unsorted, one instance   stable        <- the trap
unsorted, two instances  UNSTABLE

over ten calls:  stable+permitted 0.215x   unstable+permitted 1.250x
                 caching forbidden 1.000x
```

v0.13 priced an unstable prompt prefix at 1.24x of no cache at all. The number
survives the move. What changed is that an unsorted tool list is perfectly
stable *inside one process* — a dict preserves insertion order, so calling twice
proves nothing — and differs across two. No session means no sticky routing, so
reaching two instances is the design rather than bad luck, and a single-process
test can never see it.

`2026-07-28` is also the first revision where the server *states* whether you may
cache the list at all, through `ttlMs` and `cacheScope`. The reference SDK ships
`ttlMs=0` — never cache, the safe default, and the one that forgoes the 0.215x.
The audited stdlib server ships sixty seconds, public. Neither is wrong and they
disagree, which is why the hint is a column rather than an assumption.

## The path that was about to break

`DATA19` was `parents[1] / "data"` in v0.19 and was correct there. Copied into
Part 20's directory it resolves to protocol scenarios and recorded MCP
contracts, and `/headroom` would have reported a ceiling over zero questions
rather than raising. **Tenth occurrence.** It is now
`parents[2] / "part-19-agentic-rag" / "data"`, `DATA20` is the one relative
path, and the docstring was re-read on the way past — v0.17's was carried
forward describing Part 16's graph specs and nobody noticed for two parts.

## Run it

```bash
uv run python parts/part-20-mcp-protocol/capstone/app.py --demo   # steps 58–63
uv run python parts/part-20-mcp-protocol/capstone/app.py          # then /mcp
```
