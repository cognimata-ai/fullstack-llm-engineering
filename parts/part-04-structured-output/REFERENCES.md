# Part 04 — references

Source attribution, and what we changed. Licence classes and the full obligation
list live in the root [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md).

## Adapted here

### `WenyuChiou/awesome-agentic-ai-zh` — MIT

`examples/stage-3/06-schema-design/starter_bad.py`,
`examples/stage-3/06-schema-design/starter_good.py`,
`examples/stage-3/06-schema-design/test.py`,
`examples/stage-3/05-error-handling/starter.py`

**Licence verified 2026-08-23** by reading the repository's `LICENSE` directly:
MIT, © 2026 Wenyu Chiou.

**Taken — the pedagogical device.** The bad/good schema pairing is the source's
idea and it is a good one: hold the model and the question fixed, change only
the schema, and watch tool selection move. The two capabilities it uses
(`process_data` and `convert_temperature`) are kept, including `process_data` as
the God Tool.

**Changed:**

*Re-authored in English.* The source's prose, comments and assertion messages
are Traditional Chinese throughout. Same treatment Part 01 gave
`Haozhe-Xing/agent_learning`'s fake provider.

*Two tools became four.* Two tools cannot show the failure the part is about. A
God Tool absorbs calls that belonged to *other* tools, so the effect needs
enough tools for there to be somewhere else for a call to belong. Added
`lookup_order` and `send_message`/`notify_customer`.

*Moved onto `llm_call`.* The source constructs an `OpenAI` client pointed at
Ollama inline, so the exercise runs on one path. Ours takes a `ToolSpec` and
runs on all three, which is also what makes the wire-format comparison possible
at all — the source never sees the Anthropic encoding.

*The verification became a grader.* The source's `test.py` mocks the client and
asserts that a canned response was parsed. That checks the parsing, not the
schema. Ours checks the schema directly — every parameter typed, described,
required and enumerated — and separately grades a linter the learner writes.

*The structured-error pattern is the source's, extended.* `05-error-handling`'s
`{"error", "retry_hint"}` dict returned as a tool result rather than raised is
its idea, kept and credited. What is added here is the validation in front of it
(`validate_tool_call`), the actionable rendering of the failure
(`describe_errors` rather than `str(exc)`), and the hop bound.

**Not taken:** the ReAct loop in `05-error-handling/starter.py`. A multi-step
agent loop is Stage 3; this part does one round trip on purpose, and Part 13
builds the loop with the bounding it needs.

### `jamwithai/production-agentic-rag-course` — MIT

`src/services/agents/models.py`, `tests/unit/services/agents/test_models.py`

**Licence verified 2026-08-23**: MIT, © 2025 Jam With AI. Already adapted for
`src/fsllm/config.py` and the Ollama adapter in Part 01.

**Taken — the shape of a structured-output model.** `GuardrailScoring`,
`GradeDocuments` and `RoutingDecision` are the pattern this part's `Ticket` and
argument models follow: a small Pydantic class per decision, `Field(description=)`
on every field so the description reaches the schema, `Literal` rather than
`str` for closed sets, and bounds (`ge`, `le`) declared rather than checked
later. Its `test_models.py` is the model of a validation test suite — boundaries,
both enum branches, defaults, and the rejection case.

**Changed:** the source's models are validated only where a LangChain
`with_structured_output` call happens to construct them, so a malformed reply
raises out of the graph. Here the same models feed
`fsllm.structured.call_structured`, which validates and **repairs** — see below.
The `Literal` and `Field(ge=..., le=...)` conventions are kept unchanged because
they were already right.

## Written here

| Component | Evidence that it had to be |
|---|---|
| **The repair loop** (`fsllm.structured`) | The ToC's own audit: grepping all 41 trees for retry/tenacity/backoff returned two irrelevant hits. Nothing feeds a validation error back to the model. The ones that validate either raise or fall back to a regex. |
| **`should_repair` — the retry/repair distinction** | Nowhere in the pool is a schema failure distinguished from a transport failure. It is the intellectual core of this part and it is entirely ours. |
| **`describe_errors`** | `str(ValidationError)` opens "1 validation error for Ticket". No source renders a validation failure into something a model can act on. |
| **`ToolSpec` and its two encodings** | Every repository in the pool writes tools in one provider's format. None can switch paths without rewriting them. |
| **`harden()`** | `strict` is silently downgraded on an open schema, and `model_json_schema()` emits an open one. Nothing in the pool closes it. |
| **The schema linter** | Eight checks, including the God Tool and the overlapping-description pair. No source lints a tool spec at all. |
| **The startup tool review** (capstone) | Ours. |

## A note on the harness change

Part 04 is the first part to change `src/fsllm/` since the scaffold. That is
deliberate and recorded in the production order: *"v0.4 (Part 04): tools and a
structured-output schema join `ask()`."*

The rule it respects is the one from Part 01 — **do not add a second way to reach
a model**. Tools and `output_schema` are parameters on `llm_call()`, not a
parallel client. `call_structured()` is a layer *above* the facade that calls it
repeatedly; it does not bypass it, so the cost meter, the retry ladder and the
budget gate all still apply, once per call, including to repairs.

Two defects were found while testing the change rather than after shipping it,
and both now have regression tests:

- `effort` and `format` share one `output_config` object on the Anthropic path.
  Assigning it twice silently dropped whichever went first — the request
  succeeds and one of the two settings simply never happened.
- The fake provider's schema synthesiser ignored `minimum`/`maximum`, so it
  emitted "valid" instances that a bounded field rejects. That turned every
  constrained field into a phantom repair and would have made the fake useless
  for the loop it exists to exercise.

## Read but not copied

`dipakkr/ai-engineering-guide` → `code/07-structured-output/main.py`,
`04-agents-and-orchestration/02-tool-use-and-function-calling.md` (**no licence**
— the most restrictive state, not the least; confirmed 2026-08-23, the repository
has no licence file at its root). Read to establish what the existing treatment
covers. Nothing here derives from it.

## Facts verified against primary sources, not memory

- Structured output on the Anthropic path is `output_config={"format": {"type":
  "json_schema", "schema": ...}}` on `messages.create`. The older top-level
  `output_format` parameter is deprecated; `client.messages.parse()` takes
  `output_format=<PydanticModel>` and is a different surface.
- Strict tool use is `strict: true` **as a top-level field on the tool
  definition**, beside `name`/`description`/`input_schema` — not on
  `tool_choice` — and requires `additionalProperties: false` plus `required`.
- Anthropic has no `"tool"` message role. A tool result is a `tool_result`
  content block on a **user** turn, carrying `tool_use_id`; the assistant turn's
  `tool_use` block must be replayed alongside it.
- Parallel tool calls must have **all** their results returned in a single user
  message. Splitting them across messages is accepted and trains the model to
  stop calling in parallel.
- Tool definitions are re-sent on every request, so they are a per-turn cost for
  the life of a session rather than a one-off.

## What this part deliberately does not claim

The twelve-question tool-selection eval in `worked_example.py` is a **smoke
test**, and the chapter, the slides and the worked example all say so. By Part
03's own power table, twelve cases cannot establish that the hardened spec is
better — they can only catch a spec that is broken.

Demonstrating the real effect needs a live small model, which is why
`score_toolset()` exists and why the offline demonstration stops short of
running it. The fake provider does not choose tools when the choice is
unforced — guessing which tool a real model would have picked would make an eval
read as if it had measured something. That limit is printed by the worked example
rather than left for a reader to discover.
