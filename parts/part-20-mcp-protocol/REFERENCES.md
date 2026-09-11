# Part 20 — references, licences and what changed

## Sources, with licences read at source

Every licence below was read from the repository's own `LICENSE` file on
2026-09-11 via `raw.githubusercontent.com`, not from GitHub's metadata, which
was missing for fifteen of the forty-one audited repositories and wrong for one.

| repository | licence | class | verified |
|---|---|---|---|
| `microsoft/mcp-for-beginners` | **MIT** (Microsoft Corporation) | adapt, with attribution | read at source |
| `rohitg00/ai-engineering-from-scratch` | **MIT** (Rohit Ghumare, 2026) | adapt, with attribution | read at source |
| `DataTalksClub/llm-zoomcamp` | **none found** | **reference only** | checked at source |

The third row is the important one. `main` and `master` were both checked for
`LICENSE`, `LICENSE.md`, `LICENSE.txt` and `COPYING`; none exists. No licence is
the **most** restrictive state, not the least, so nothing in this part is copied
from it. Its client was read, its behaviour characterised, and the behaviour
re-implemented here from scratch under names of our own.

### The `rohitg00` trap, and how it turned out

`rohitg00/ai-engineering-from-scratch` is the only repository in this curriculum
on **both** the adapt-freely list and the known-broken list. Part 11 measured its
LLM-judge at the majority baseline (κ +0.115), Part 15 ran its five-layer cost
governor and found four of the five layers never fire, and its "NF4" quantiser
is uniform int4. Adapting from it is permitted; trusting it is not.

So its MCP server was read against the specification rather than assumed, and
**it holds up**. `phases/13-tools-and-protocols/07-building-an-mcp-server/code/main.py`
is a correct `2026-07-28` stateless server: no handshake, `_meta` validated per
request, `server/discover` implemented, `resultType: "complete"`, `ttlMs` and
`cacheScope` on cacheable results, and `-32602` for a missing resource per
SEP-2164. Its `-32022` for an unsupported version is not invented either —
the reference SDK names the same integer as `UNSUPPORTED_PROTOCOL_VERSION`,
which was checked rather than taken on trust.

Two things in it are worth naming, and neither is a defect in the protocol
handling:

- **The published schema is decorative.** `notes_search` declares
  `{"type": "integer", "minimum": 1, "maximum": 50}` for `limit`, and the only
  reason that is enforced is a hand-written `if` in the executor. `notes_list`
  declares `{"type": "string"}` for `tag` and enforces nothing, so `tag=42` is
  accepted, matches nothing and returns an empty list with no error. This is
  Part 17's *"a published type is not an enforced type"* on a server, and the
  chapter says so.
- **`isError` collapses two populations.** An unknown tool and a tool that
  raised return the identical result shape. That is not a bug in the source —
  the reference SDK does exactly the same, verified — which is precisely why it
  is a finding about the protocol rather than about a repository.

**What was adapted:**

| from the source | here | what changed |
|---|---|---|
| the stateless envelope shape | `fsllm.mcp.Server._check_envelope` | driven from `Envelope` data, not branched on a version string |
| `complete()` / `resultType` | `Server._complete` | the same idea; cache hints come from a `CacheHint` record |
| `request_meta()` | `Client.meta` | unchanged in content |
| the `_meta` key strings | `VERSION_KEY` and friends | re-verified against `mcp.types.PROTOCOL_VERSION_META_KEY` |
| `RpcProblem` | `RpcError` | a frozen record, and `classify_rpc` added over it |
| `-32022` | `UNSUPPORTED_PROTOCOL_VERSION` | verified against the SDK constant before use |

**What was added that the source does not have.** A second revision, so the two
can be crossed; `Envelope` as data; correlation by `id` with the naive mode kept
as a switch; the three-stage crossing; and the conformance check. The source has
one revision and no client, so none of those had anywhere to live.

### `microsoft/mcp-for-beginners` — MIT, adapted

Files read: `01-CoreConcepts/README.md`, `01-CoreConcepts/mcp-2026-07-28.md`
(the ToC's path ends `-release-candidate.md`; the file has since been renamed and
its status is now *Final*), `03-GettingStarted/01-first-server/solution/python/server.py`
and `03-GettingStarted/02-client/solution/python/client.py`.

The RC lesson is the best prose treatment of `2026-07-28` anywhere in the pool
and it is the source for the revision table: the six SEPs, the header changes,
the `ttlMs`/`cacheScope` caching contract, the Multi Round-Trip replacement for
held-open elicitation streams, the deprecation list and the `-32002` → `-32602`
change. `fsllm.mcp.Envelope`'s seven fields are that lesson turned into a record.

**Two verified defects in its Python solutions**, both recorded rather than
reproduced:

- `03-GettingStarted/01-first-server/solution/python/server.py` opens
  `from mcp.server.fastmcp import FastMCP`, which **does not run** on the
  current SDK: `mcp` 2.x renamed `FastMCP` to `MCPServer`, and the
  `ModuleNotFoundError` says so. Verified by running it. This part's
  `data/probe_server.py` imports `mcp.server.mcpserver.MCPServer` with a
  fallback, so it works on both.
- `.../02-client/solution/python/client.py` iterates `session.list_resources()`
  directly. That returns a `ListResourcesResult`, and iterating a pydantic model
  yields `(field_name, value)` pairs — so the loop prints `('meta', None)` and
  friends rather than resources. The tools branch four lines below does the
  correct `tools.tools`, which is what makes it a slip rather than a
  misunderstanding.

Neither file is adapted. The prose is.

### `DataTalksClub/llm-zoomcamp` — no licence, reference only

Files read: `cohorts/2025/0a-agents/mcp_client.py` and `homework.md`. **Nothing
was copied.** What the chapter and `fsllm.bridge` use is a characterisation of
two behaviours, re-implemented independently:

- **The correlation gap.** `_send_request` writes a frame, calls
  `readline()`, and returns `response.get("result", {})` without ever reading
  `response["id"]`. `fsllm.mcp.Client(correlate=False)` reproduces the
  *behaviour* so it can be measured; the code is ours and the failure is
  demonstrated rather than asserted.
- **The rebuilding adapter.** `convert_mcp_tool_to_function_format` rebuilds each
  parameter as `{type, description}`, truncates the tool description at the first
  blank line, hardcodes `additionalProperties: False`, and falls back to
  `prop_name.replace('_', ' ').title()` when a parameter has no description.
  `fsllm.bridge._rebuilt` is a re-implementation of that behaviour class, written
  from the description above, and its docstring says so.

Its `initialize` announces `protocolVersion: "2024-11-05"` — two revisions
behind `2025-11-25` and three behind current. That is quoted in the chapter as a
fact about the pool, not as a criticism of a teaching repository.

## The three decisions taken before any code

### 1. TypeScript: not here

`CLAUDE.md` names MCP servers as one of the two places TypeScript is allowed,
and there is currently no `.ts` file in the tree. This part does not add one,
and the reasoning is not cost avoidance — though the cost is real: a second
toolchain, a second linter, a second type checker and a second CI leg, none of
which `make check` has today.

The reason is that **Part 20's subject is the wire, and the wire is
language-neutral**. A second implementation of the same JSON-RPC frames in a
second language would halve the budget and measure nothing new. Worse, it would
add an *implementation* variable to a comparison whose entire point is to hold
the implementation fixed and vary the protocol revision — Part 14's rule about
holding one model fixed across four patterns, applied here.

Every source this part draws on is Python, including Microsoft's own
`solution/python`. The place to cash the TypeScript decision is where TypeScript
is load-bearing: a server other people install (Part 21, the shipping
extension) or the web front end. Recorded here so the decision is found rather
than re-taken.

### 2. `mcp`: an extra CI installs, and the main line is stdlib

Measured in a throwaway venv at a pinned version, the way Part 17 measured five
agent frameworks: **`mcp` 2.2.0 is 28 wheels and 32 MB**, with no inference
runtime and no vector database. The `langgraph` extra already in the tree is 36
wheels and 53 MB.

Against the three reasons that exclude `docling`, `fastembed` and the five agent
frameworks:

| reason | applies? |
|---|---|
| brings an inference runtime | **no** |
| CI runs `uv sync --all-extras` | yes, and that is the point |
| `import fsllm` must stay clean | yes, neutralised by `available()` |

Exactly one applies and it is handled the same way `fsllm.lg` handles it. So it
is admitted as an extra, on the same bargain: **admitting it is what makes
`conformance` a check rather than a claim.**

But the main line is the standard library, and the ToC's note that the free path
here is the *better* path is right for a specific reason. The subject is a
published specification; a library is one reading of it. `fsllm.mcp`, the
exercise, the notebook and the capstone import nothing from `mcp`. Verified: in
an environment without the extra, `import fsllm` succeeds and `mcp` is not in
`sys.modules`.

One more thing was verified rather than assumed — `src/fsllm/mcp.py` and the
top-level `mcp` package do **not** shadow each other. Python 3's absolute
imports mean `import mcp` inside `fsllm.bridge` resolves to the installed
package. There is a test.

### 3. The measurement a vendor's checkpoint cannot move

Three, and each needs no model:

1. **A protocol is a dated document, so cross-revision behaviour is decidable.**
   The five-cell matrix, and the finding that the silent cell is the one that
   *succeeds*.
2. **The transport is lossless and the adapters are not.** Which required
   establishing the first half rather than assuming it.
3. **Part 17's instruments transfer — but not all of them, and one had to be
   added.** See below; this is the answer to the question the handoff asked, and
   it is not the answer that was expected.

## Did Part 17's instruments transfer?

Checked rather than assumed, and the answer has a "no" and an addition in it.

| Part 17 instrument | transfers? | note |
|---|---|---|
| `Loss`, `Fidelity` | **yes, reused literally** | the same types, so the tables read side by side |
| `losses`, `dropped`, `leaks` | **yes** | all fire on the wire |
| `invented` | yes, **re-pointed** | measured against what the server published, not the author |
| `on_incomplete` | **no** | it measures a derivation from a docstring; a hand-written server schema has none |
| `handling`, `on_failure` | partly | the population changes: MCP has two failure channels where Part 17 had one |
| `Surface`, `accounting`, `absent` | yes, **strongest row** | `carriage` is the same computation over `ToolResult` rather than `AgentRun` |
| `Bound`, `bounds_a_resource` | no | MCP has no bound of any kind, which is itself worth reporting |
| `prefix_chars` | yes, **and it gains `ttlMs`** | the protocol now states a cache lifetime |

**And one instrument had to be added**, which is the useful part of checking.
`fidelity` counts a claim as **present**. At Part 17's boundary that was right —
a runtime deriving a schema either carries a description or drops it. A client
adapter can *manufacture* one, so presence scores the fabricated value exactly as
it scores the real one, and the adapter that rebuilds every parameter from
scratch then outscores the one that changes nothing: **22 against 16 on this
part's three tools**. `fsllm.bridge.faithfulness` counts equality on the same
denominator; the gap is `Crossing.unfaithful`.

Found by running the worked example and reading the table, not by the suite —
the sixth bug in this curriculum found that way.

## What the fixture generator refused to assume

`data/make_fixtures.py` verifies **twelve** properties before writing a byte, and
regenerates byte-identically (md5 checked twice). Four of them are the chapter's
headline claims: that the transport is lossless on all six tools, that presence
prefers the worst adapter while faithfulness does not, that exactly one
cross-revision pairing succeeds without agreeing, and that an unsorted prefix is
stable in one process and unstable across two.

## Known gaps

- **No HTTP transport.** `Mcp-Method` and `Mcp-Name` (SEP-2243) are required on
  Streamable HTTP and are named in the chapter, but everything here runs over
  stdio and an in-process transport, so the header-versus-body disagreement a
  server must reject is described rather than measured.
- **No authorization.** The `2026-07-28` OAuth hardening — `iss` validation per
  RFC 9207, Client ID Metadata Documents, the DCR deprecation — is out of scope
  and belongs with Part 21's shipping material.
- **No Tasks and no MCP Apps.** Both graduate to formal extensions in this
  revision. The Extensions framework is described; neither extension is
  implemented.
- **Multi Round-Trip Requests are described, not built.** `InputRequiredResult`
  and the echoed `requestState` are the stateless replacement for a held-open
  elicitation stream. Building one needs a client that can prompt a user, which
  this product does not have.
- **`Contract` cannot model JSON Schema 2020-12.** SEP-2106 makes `oneOf`,
  `anyOf`, `$ref` and `$defs` legal in an `inputSchema`, and `Param` has five
  fields. `fsllm.bridge.dropped_over_wire` reports what it cannot model rather
  than silently ignoring it, which is the honest limit on every fidelity number
  in this part: a tool using composition is measured as if it did not.
- **The conformance scenarios are nine.** Enough to catch a real disagreement
  (it did), not enough to be a conformance *suite*. The official one lives at
  `modelcontextprotocol/conformance` and, since SEP-2484, a Standards Track SEP
  cannot reach Final without a matching scenario in it.
