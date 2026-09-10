# Part 13 — references, and what we changed

## Sources the ToC names

| Source | Files read | Licence | What we did |
|---|---|---|---|
| [`huggingface/agents-course`](https://github.com/huggingface/agents-course) | `units/en/unit1/dummy-agent-library.mdx`, `units/en/unit1/agent-steps-and-structure.mdx` | Apache-2.0 | Adapt-freely list. **Read 2026-09-10.** Nothing taken as code — the unit is prose plus notebook cells against `huggingface_hub.InferenceClient`, which is not a provider in this harness. Read for the JSON-blob dialect's exact grammar, which `fsllm.react` re-implements, and for one teaching point this part turns into a measurement. |
| [`keyuchen21/agentic-engineering-handbook`](https://github.com/keyuchen21/agentic-engineering-handbook) | `tutorials/agent-loop/v1_basic_agent.py`, `tutorials/agent-loop/v1-model-as-agent.md` | **MIT — verified at source** | See the licence note below. Nothing taken as code; its design is four filesystem tools against the Anthropic SDK directly, and this curriculum reaches a model only through `llm_call`. Read for the native-tool-calling loop's shape, and for four defects recorded below. |
| [`datawhalechina/hello-agents`](https://github.com/datawhalechina/hello-agents) | `code/chapter4/ReAct.py`, `code/chapter4/tools.py`, `code/chapter4/llm_client.py` | **CC BY-NC-SA 4.0** | **Avoid list.** Read only, and described in prose below rather than quoted, because share-alike is viral and this repository will not take a line of it. It is the source of the bracket dialect's grammar, which is re-implemented here from the format itself. |

### The licence note, because the ToC and `CLAUDE.md` disagreed

`CLAUDE.md`'s rule is that a source marked "Adapt" in the table of contents but
absent from the verified-permissive list is **not** to be adapted:
*an unverified licence is not a permissive one.* `keyuchen21/agentic-engineering-handbook`
was in exactly that position.

So it was verified rather than assumed, the way the original audit was done —
by reading the repository's own `LICENSE` file rather than GitHub's metadata,
which was missing for fifteen of the forty-one audited repositories and wrong for
one. Fetched 2026-09-10:

```
https://raw.githubusercontent.com/keyuchen21/agentic-engineering-handbook/main/LICENSE
MIT License
Copyright (c) 2026
```

MIT, and adaptable with attribution. It is now in `THIRD_PARTY_NOTICES.md` with
that verification recorded. Nothing was in fact adapted — the loop here shares no
line with it — but the row exists so the next part that wants to does not have to
re-check.

The same check was run on `datawhalechina/hello-agents`, where GitHub reports
`NOASSERTION` and `CLAUDE.md` says CC BY-NC-SA. `LICENSE.txt` at source is
`Attribution-NonCommercial-ShareAlike 4.0 International`. `CLAUDE.md` is right and
the avoid-entirely instruction stands.

## What the sources actually do, verified

A claim about a source gets checked before a chapter repeats it. Six claims,
checked by reading the files.

**Both loops carry only the message array.** This is the ToC's premise for the
part and it holds. `hello-agents`' `ReActAgent` keeps `self.history`, a flat list
of strings. `keyuchen21`'s `agent_loop(messages: list) -> list` takes and returns
the message list and nothing else. Neither counts a token, prices a call, records
a tool failure, or looks at whether a call has been made before.

**One of them returns the same value for "finished" and "gave up".** `ReActAgent.run`
returns the final answer on success and falls out of its `while` returning `None`
when `max_steps` is reached — so a caller cannot distinguish the two, which makes
an agent's failure rate unmeasurable rather than merely unmeasured. This is why
`fsllm.agent.StopReason` has seven values.

**The bracket grammar forces a one-argument registry.** `ToolExecutor` stores
`{name, description, func}` per tool and `getAvailableTools()` renders
`- {name}: {description}`. There is no schema anywhere, and the registered tool
is `search(query: str) -> str`. That is not a simplification for teaching:
`Action: tool_name[input]` has one slot and no key, so there is nowhere a second
value could go and no name for the first. `fsllm.react.SLOT` and `bind_slot`
document the consequence and push it as far as it goes — a tool with exactly one
parameter can still be validated, because the *registry* knows the key even
though the grammar does not.

**A missing credential is returned as a fact.** `tools.py`'s `search` returns an
error *string* when the API key is unset, and every exception path returns a
string too. Returning it to the model is right — an agent that cannot read its
own errors cannot correct them — but nothing records that a failure happened, so
a configuration error and a real answer have the same type. `ToolResult.ok` is
the missing half, and the worked example's lab five shows what three identical
failures look like when something counts them.

**The native loop is `while True:` with no bound at all.** `keyuchen21`'s
`agent_loop` has no step cap, no token counter, no cost gate and no abort. Its
docstring says "the model controls the loop", which is literally true and is the
problem. There is also no `cache_control` anywhere, while the loop re-sends the
whole growing `messages` list every iteration — the exact shape that makes the
prompt quadratic in the step count, priced in the chapter's four-row table.

**A schema constrains the shape of an argument, not its meaning.** The same file
gives its `bash` tool `{"command": {"type": "string"}}`, which validates every
shell command ever written, and then guards it with a denylist of five substrings
before running it with `shell=True`. The workspace guard (`safe_path`) is applied
to the three file tools and not to the shell tool, so it constrains the tools that
did not need constraining. We record the class of the defect rather than a bypass:
a denylist over a free-form string is a guess about what an attacker will type,
and a boundary that one of four tools ignores is not a boundary. This part's
calculator is the contrast — an allowlist of syntax nodes, plus a bound on the
exponent, because a closed grammar is not a closed *cost*.

**The stop sequence is load-bearing, and the source says so.** `agents-course`
demonstrates the failure first — the model writes `Observation:` and then
fabricates the observation and the final answer — and then fixes it with
`stop=["Observation:"]`. That is the correct fix and this part adds the half the
notebook does not need and a product does: **the loop applies the cut itself**,
because a provider was *asked* to stop and a proxy that drops the parameter, a
server that ignores it or a streaming path that emits the token anyway all end
with the fiction intact.

## The decisions this part had to make

**The ToC's "we author" field names one thing; the measurements are ours.** The
table of contents asks for a loop object carrying step count, cumulative tokens,
a recent-tool-call ring buffer, an abort token and a byte-stable system prompt,
"since every implementation in the pool carries only the message array". That is
`fsllm.agent.AgentRun` and `Limits`, and it is built as specified. The **"You
build"** and **"Free path"** fields are truncated in the artifact's own stored
HTML — the ellipsis is in the source, so fetching it recovers nothing — which
makes the missing detail a design decision rather than a fact. What we chose:

*The grammar measured without a model.* Nothing in the pool asks whether a
request can survive its own format. `fsllm.react.round_trip` and `survives` are
the instrument, and the finding — two dialects, identical rates, disjoint
failures — is the part's headline and needs no model, no key and no network.

*The third tool is a corpus search, not a web search.* The ToC names a `ddgs`
web search. A network dependency is not viable here for the reasons `fastembed`
and `docling` are not: CI runs `uv sync --all-extras` so an extra is not optional
where it matters, and a graded check may not open a socket. The substitute is a
search over Stage 2's own fifty-eight-document corpus, which is strictly better
for this curriculum — it makes retrieval something the loop *decides* to do,
which is the whole of v2. The web tool survives as the worked example's
`broken_tool`: registered without credentials, failing every call, and
demonstrating precisely the defect the audited source ships.

**The scenario scripts are authored and the file declares it.** A model's
trajectory is a generative act, so it is authored rather than recorded, and
`load_scenarios` refuses a file with no declared `source` — the rule Part 10
settled on `rewrites.json`. What the generator *does* verify, because it can
without a model: every scenario needs more than one tool call (the gold does not
appear in any earlier tool result), and every gold answer is what the tools
actually returned rather than something typed in beside them.

**The grammar case set is two declared layers.** The derived layer is every
catalogue lookup the corpus can express and survives everything; the authored
layer is ten awkward arguments, each with a note saying which framing it collides
with and why a user would send it. Blending them reports 0.941 for both dialects
and hides the entire finding — Part 12's per-relation lesson, applied to a format.

**`fsllm.react` and `fsllm.agent` are not imported by `import fsllm`.** Same
reasoning as `fsllm.index`, `fsllm.graph` and `fsllm.route`: the facade stays the
facade. The loop reaches a model through `llm_call` and nothing else, so there is
still one retry ladder, one cost gate and one usage record.

**The scripted model is a provider, not a second way to reach a model.**
`fsllm.agent.scripted` returns a `FakeProvider`, which is the harness's existing
extension point. That matters more than it sounds: the fake provider runs
`check_tool_turns`, so a loop that appends a tool result without the assistant
turn that asked for it is rejected in the tests rather than in production.

## What this part changed in the library

`fsllm.react` and `fsllm.agent` are new. Nothing else changed — no existing
module was touched, which is worth stating because Parts 04, 05 and 12 each had
to modify the harness and this one did not.

## Two bugs this part found in its own instruments

**The stop-sequence cut reached the parser and not the transcript.** The loop
truncated the reply it *parsed* at `Observation:` and then appended the model's
full reply to the conversation, so the invented observation stayed in the
transcript one turn above the real one, in the same channel and the same shape.
The defence was cosmetic. Found by running the worked example and reading the
output rather than by the suite — the class of bug `CLAUDE.md` records twice
already — and pinned by
`tests/test_agent.py::test_the_cut_reaches_the_transcript_and_not_only_the_parser`.

**`price_loop` let a cached prefix be larger than the prompt that contained it.**
The prefix was counted with the tool definitions in it and the trajectory was
counted without them, so the "read" column came out larger than anything that had
ever been sent. It now refuses a `prefix_tokens` above the smallest prompt, with
a message naming the actual cause: two counters. Same class as Part 12's
`Communities` carrying the resolution it was scored at — a number is only
comparable to a number measured the same way.

## Known gaps, recorded rather than papered over

**No real model ran a loop in this part.** Every number comes from a scripted
provider, which is deliberate — it is what makes the numbers properties of the
loop rather than of a checkpoint — and it means this part measures nothing about
*format compliance*, which is the other half of choosing between the dialects. A
model that cannot reliably produce a fenced JSON blob is a real cost of the json
dialect and it is not measured here.

**The collision rate is a fact about the fixture.** Four of twelve scenarios
collide because four were written to. The mechanism is structural and transfers;
the rate does not.

**`/agent` on the fake path calls no tools.** The offline provider answers in
prose when tool choice is unforced, so the capstone's agent command is a real
feature only on the local and frontier paths. It is left visible rather than
special-cased, because a run that answers a two-lookup question with zero tool
calls is the exact failure `AgentRun.tool_calls` exists to expose.

**Nothing here bounds a doom loop.** The ring buffer counts identical calls and
`AgentRun.repeats` reports them. Detection and policy are Part 15's, per the ToC,
and putting a threshold here would settle that question quietly in a module
nobody would look in.

**The caching table is arithmetic, not an observed cache.** It prices measured
token counts against a published rate card. A real cache also misses on the first
call of every session and on every TTL expiry, so the rolling row is a ceiling on
what caching can do for a loop. The *ratios* do not depend on the token counter's
calibration, because every row counts the same tokens; the dollars do.

**No sandbox.** The calculator is an allowlist over an AST and the search tool
reads a committed corpus, so neither needs one. A tool that runs code or touches
a filesystem does, and the audited implementation's `shell=True` plus a
five-substring denylist is the shape to avoid rather than the shape to copy.
Sandboxing is out of scope here and recorded as out of scope rather than
attempted.
