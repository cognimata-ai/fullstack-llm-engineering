% Structured output and tool calling
% Part 04 · Stage 1 — Talking to models
% Cognimata · Fullstack LLM Engineering

## The line where prose stops

```python
try:
    data = json.loads(response.text)
except json.JSONDecodeError:
    data = {}
```

- Mistakes **valid JSON** for the **right JSON**
- Discards the one artefact that could fix it — the reply
- Treats a bad shape like a dropped packet. Opposite fixes

::: notes
The parse is the easy half. `{"priority": "urgent"}` parses fine when the field
was declared an integer 1–5.
:::

## Two mechanisms, two jobs

- **Constrained decoding** — send a schema, get that shape.
  For an extraction, a classification, a summary
- **Tool calling** — send tools, get a decision.
  For *whether* and *which*

Forcing one tool to get JSON works, and costs you the model's ability to
say "none of these".

# The schema is the prompt

## Three defects, each ordinary

```python
{
    "name": "process_data",
    "description": "Process data.",
    "parameters": {
        "type": "object",
        "properties": {"data": {"type": "string"}},
    },
}
```

- **God Tool** — verb with no object, one loose string. Nothing fails to fit
- **A label, not an instruction** — tells a model nothing about your system
- **No required, no enums, all strings** — it cannot be violated, so you
  learn nothing when it is wrong

## Five properties, every tool

| Property | Why |
|---|---|
| Says **when not to** | The only thing separating two plausible tools |
| Every param described | The name is not documentation |
| Real types | A number typed string is one you won't notice is wrong |
| `enum` on closed sets | Caught error vs. quietly wrong answer |
| `required` + closed | Without both, `strict` is silently ignored |

::: notes
Pydantic's model_json_schema() emits neither `required` nor
`additionalProperties` by default, so a schema derived from a model is open
until something closes it. `harden()` does.
:::

## The enum earns its keep

A small model asked to convert 32 Celsius sends:

```python
{"value": "32", "from_unit": "Celsius"}
```

- Pydantic coerces `"32"` → `32.0` **silently** — the loose type costs nothing
- The capitalised `"Celsius"` is caught, and **only** because of the enum
- Drop the enum: the call succeeds, converts from the wrong unit, returns a
  plausible number

## One spec, two wire formats

| | OpenAI-compatible | Anthropic |
|---|---|---|
| Shape | `{"type": "function", ...}` | flat object |
| Schema key | `function.parameters` | `input_schema` |
| Arguments arrive as | a JSON **string** | a decoded object |
| Tool result | `role: "tool"` | block on a **user** turn |
| Force a tool | `"required"` | `{"type": "any"}` |

::: notes
Anthropic has no tool role at all. The assistant turn carrying the tool_use
block must be replayed or the result answers a call the API never saw — and
the error you get back is about content block ordering, naming the symptom.
:::

## Tools cost tokens before they are called

- Definitions are sent on **every** request, not once
- A good four-parameter tool: **150–250 tokens**
- Twenty tools: **4–5k tokens every turn**, for the session

Past ~20 tools selection accuracy falls too. Cut the *number* of tools,
not the quality of each description.

# Constraining is not validating

## Four ways a constrained reply is still wrong

- **Truncated** at `max_tokens` mid-object — `finish_reason` says so, and
  nobody looks
- **Wrapped in prose** or a markdown fence
- **Semantically wrong** — `priority: 7` where the schema said 1–5.
  Types and enums are enforced; `ge`/`le` is not
- **A different provider** gives a different guarantee

Validate every reply. The constraint makes validation pass more often —
it does not replace it.

## The repair loop

```python
turns += [
    Message("assistant", bad_output),
    Message("user", repair_prompt(complaint, schema)),
]
```

`repair_prompt` carries the complaint, the schema, and
"return only JSON, no prose, no fence".

- **Replay the model's own output** — a complaint about text it cannot see
  produces a second wrong answer
- **Make the complaint actionable** — field, rule, received value
- **Re-send the schema** — it is working from a conversation now

## A repair is not a retry

| | Retry ladder | Repair loop |
|---|---|---|
| Triggered by | 429, 5xx, timeout | validation failure |
| Sends | the **same** request | a **different** one |
| Fixes | a transient condition | the model's own mistake |
| Counted as | `attempts` | `repairs` |

::: notes
Add the counters together and neither means anything — you cannot tell an
unreliable network from an unusable schema, and those have opposite fixes.
Repairing a 429 buys a second 429, and wrapping it in a schema error throws
away the status code and the Retry-After the ladder needs.
:::

## Bound it, then read the rate

- Two repairs is the ceiling. A third rarely helps
- Every repair is a **billed call**

**The repair rate is a schema-quality metric.** One call in fifty: the loop
is working. One in three: the loop is hiding a bad schema behind a cost you
stopped noticing.

Tag repairs separately in the ledger so it is a number, not an impression.

## Errors are data, not exceptions

```python
{
    "error": "arguments failed validation",
    "detail": "- from_unit: expected celsius|fahrenheit",
    "retry_hint": "call again matching the schema",
}
```

A tool that raises ends the turn. A tool that returns the failure gives the
model something to act on — once. Five times is the doom loop Part 13 bounds.

## Measure it, do not argue about it

- **Selection accuracy** — clean ground truth, so: paired, McNemar,
  interval. Part 03's machinery, new question
- **Repair rate** — needs no labelling at all; it falls out of the loop
  you already run

This part's twelve-question eval is a **smoke test**, and says so. By Part
03's own power table, twelve cases establish nothing.

## What to actually do

1. Format constraint for a shape, tools for a decision
2. Write the description properly — when to use it, when not to
3. Type the types, enum the closed sets, require, close
4. One definition: a model that makes the schema **and** validates the reply
5. Validate every reply, constrained or not
6. Repair with the error text, twice, counted separately
7. Tool failures as data with a hint — when the model could act on it
8. Watch the repair rate

## What survives

- `ToolSpec` encodes for either provider; `harden()` makes `strict` mean
  something
- `call_structured()` reports **attempts** and **repairs** as separate numbers
- An eight-check schema linter, including the two that need judgement
- v0.4: tools go through the linter **at startup**, and a spec that fails
  does not load

Next: the context window as a budget, and prompt caching — the highest-leverage
cost technique in production, implemented by nothing in the pool.
