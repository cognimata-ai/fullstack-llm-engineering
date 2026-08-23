---
title: "Structured output and tool calling"
subtitle: "Part 04 · Stage 1 — Talking to models"
author: "Cognimata · Fullstack LLM Engineering"
---

# The line where prose stops

Everything so far has treated a model's reply as text. A person reads it, judges
it, and the judging is the product.

The moment you want the reply to *do* something — file a ticket, route a
message, call an API — the reply stops being prose and becomes an interface.
Interfaces have contracts. And the way most code enforces this one is:

```python
try:
    data = json.loads(response.text)
except json.JSONDecodeError:
    data = {}
```

That is wrong in three separate ways, and this part is about all three.

**It mistakes valid JSON for the right JSON.** `json.loads` succeeds on
`{"priority": "urgent"}` when the field was declared an integer between 1 and 5.
The parse is the easy half; the contract is the half that matters, and nothing
here checks it.

**It has no plan for the failure beyond losing it.** `data = {}` discards the
one artefact that could have fixed the problem — the model's actual reply — and
replaces it with a value that will fail somewhere else, later, with no
connection to the cause.

**It treats a model that got the shape wrong exactly like a network that dropped
a packet.** Those need opposite responses: one wants the same request sent
again, the other wants a different one. Collapsing them is why so much LLM code
retries what cannot be fixed and gives up on what can.

Ten hours. The local path is the strongest of any part so far, because a small
model gets schemas wrong constantly and that is precisely what you want to see.

## Two ways to get a shape

There are two mechanisms, and they are for different jobs.

**Constrained decoding.** You send a JSON Schema with the request and the
provider makes the reply conform — `output_config.format` on the Anthropic path,
`response_format` on an OpenAI-compatible one. Use it when you want *this one
answer, in this shape*: an extraction, a classification, a structured summary.

**Tool calling.** You send a list of tools, each with a schema for its
arguments, and the model replies with a choice: *call `convert_temperature` with
these arguments*. Use it when the model should decide **whether** and **which** —
when the answer is an action rather than a document.

The common confusion is reaching for tool calling to get structured output. It
works — declare one tool, force `tool_choice` to it — and it costs you the thing
tool calling is for, because now the model has no way to say "none of these".
Use the format constraint for a shape and tools for a decision.

The rest of this part is about what neither of them gives you.

## The schema is the prompt

Here is a four-tool spec of the kind that ships:

```python
{
    "name": "process_data",
    "description": "Process data.",
    "parameters": {"type": "object", "properties": {"data": {"type": "string"}}},
}
```

Three defects, each ordinary:

**It is a God Tool.** A verb with no object, one unconstrained string argument.
There is no question it cannot be argued into. Offer it beside three specific
tools and it will absorb calls that belonged to all of them — not because the
model is careless, but because nothing about any question *fails to fit*.

**The description is a label, not an instruction.** "Process data." tells a
model that has never seen your system precisely nothing. The description is the
only thing standing between two plausible tools, and it is the field everyone
writes last.

**No `required`, no enums, everything a string.** The schema declares almost no
constraints, so the model cannot violate it, so you learn nothing when it is
wrong.

The hardened version of the same capability:

```python
{
    "name": "summarize_table",
    "description": (
        "Use only to summarise JSON table rows already in the "
        "conversation. Do not use it for temperature conversion, "
        "order lookup or messaging."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "rows": {
                "type": "array",
                "items": {"type": "object"},
                "description": "The rows to inspect.",
            },
            "operation": {
                "type": "string",
                "enum": ["count_rows", "list_columns"],
                "description": "Which summary to compute.",
            },
        },
        "required": ["rows", "operation"],
        "additionalProperties": False,
    },
}
```

Note what did *not* happen: the tool was not deleted. It was bounded. Same
capability, and now it is reachable for one kind of question.

The five properties worth checking on every tool you write:

| Property | Why |
|---|---|
| A description that says **when not to** | The only thing separating two plausible tools |
| Every parameter described | `value` could be anything; the name is not documentation |
| Real types | A number typed `string` is a number you will not notice is wrong |
| `enum` on closed sets | The difference between a caught error and a wrong answer |
| `required` and `additionalProperties: false` | Without both, `strict` is silently ignored |

That last row is the one with a trap in it. `strict: true` asks the provider to
*guarantee* the arguments validate, and it can only do that on a closed schema.
Send `strict` alongside an open one and the request succeeds with the guarantee
quietly downgraded. Pydantic's `model_json_schema()` emits neither `required`
nor `additionalProperties` by default, so a schema derived from a model is open
until something closes it.

### The enum is doing more work than it looks like

A small model asked to convert 32 Celsius sends this:

```python
{"value": "32", "from_unit": "Celsius"}
```

Two things are wrong, and only one of them matters. Pydantic coerces the string
`"32"` to `32.0` without a word, so the stringly-typed number costs you nothing.
The capitalised `"Celsius"` is caught — and *only* because the schema declared an
enum. Drop the enum and that call succeeds, converts from the wrong unit, and
returns a number that looks entirely reasonable.

Enums are not tidiness. They are the boundary between an error you catch and an
answer that is quietly wrong.

## One spec, two wire formats

The two providers agree that a tool is a name, a description and a schema, and
disagree about everything after that.

| | OpenAI-compatible | Anthropic |
|---|---|---|
| Shape | `{"type": "function", "function": {...}}` | flat object |
| Schema key | `function.parameters` | `input_schema` |
| Arguments come back as | a **JSON string** | a decoded object |
| Tool result turn | `role: "tool"` | `tool_result` block on a **user** turn |
| Force a tool | `"required"` | `{"type": "any"}` |

None of that is interesting, and all of it has to be right. So tools are written
once as a `ToolSpec` and encoded on the way out — the same argument Part 01 made
about usage records, applied to the other direction of the call.

The row that surprises people is the last-but-one. Anthropic has no tool role at
all: a tool result is a content block on a *user* message, and consecutive
results merge into one turn. The assistant turn carrying the original `tool_use`
block has to be replayed too, or the result refers to a call the API has no
record of. Get that wrong and the error message you get back is about content
block ordering, which names the symptom and not the cause.

### More than one at a time

A single assistant turn can contain several tool calls. The model wants the
weather in Berlin *and* in Lisbon, and asking for both at once is one round trip
instead of two.

Two rules, and the second one has teeth. Execute them concurrently if you like —
they are independent by construction. But return **all** the results in a single
user turn. Splitting them across turns is accepted by both providers and quietly
teaches the model to stop asking for things in parallel, because from its point
of view the parallel call did not work. You lose the latency win and never see
an error.

And return a result for every call, including the ones that failed. A tool call
with no matching result is an unanswered question sitting in the history; on the
Anthropic path it is a hard error, and on an OpenAI-compatible one it is a
conversation that gets stranger the longer it runs.

### What a tool costs before it is ever called

Tool definitions are tokens. They are sent on **every** request in the
conversation, not once — the name, the description, and the full JSON Schema for
every tool you offer, whether or not the model uses one.

A well-written tool with four described parameters runs 150 to 250 tokens.
Twenty of them is four to five thousand tokens on every turn, for the life of
the session. That is a real bill and, more importantly, a real dilution: past
roughly twenty tools, selection accuracy starts falling for the same reason a
menu with two hundred items is harder to order from than one with twelve.

This cuts against the advice to write longer descriptions, and the tension is
genuine. Resolve it in this order: write the description properly first, because
a cheap tool that gets chosen wrongly costs more than an expensive one that
does not; then cut the *number* of tools rather than the quality of each. If you
have thirty, you have a routing problem rather than a tooling problem, and Part
15 addresses it with tool search rather than with shorter prose.

Part 05 makes the other half of this argument: a stable tool list is a cacheable
prefix, and reordering it on every request throws that away.

## Constraining is not validating

Here is the claim worth being careful about: even with the schema sent and
`strict` set, you do not have a valid object. You have a reply that is *likely*
to be one.

Four ways it is not:

**Truncation.** The reply hits `max_tokens` mid-object. Syntactically invalid,
and the finish reason says `length` if you look, which most code does not.

**Prose around it.** Small models in particular like to say "Here you go:" first,
or wrap the object in a markdown fence. Constrained decoding on a local server is
frequently best-effort rather than enforced — and an older server may only
understand `{"type": "json_object"}`, which constrains the reply to *some* JSON
and not to yours.

**Semantically wrong, structurally fine.** `priority: 7` where the schema said 1
to 5. Constrained decoding enforces types and enums; it does not enforce a
`Field(ge=1, le=5)`.

**A different provider, a different guarantee.** The constraint is a
provider-side feature with provider-side coverage. A harness that runs on three
paths gets three answers about how much it can rely on.

So validate. Not as belt-and-braces — as the actual contract, with the
constraint as an optimisation that makes validation pass more often.

## The repair loop

When validation fails, you have the model's output and a validator that can say
exactly what is wrong with it. Sending both back is the single highest-yield
recovery technique in this part, and nothing in the forty-one repositories this
curriculum audits does it.

```python
turns += [
    Message("assistant", bad_output),
    Message(
        "user",
        f"That response failed validation:\n{complaint}\n\n"
        f"Return only JSON matching this schema:\n{schema}",
    ),
]
```

Three things that decide whether it works.

**Replay the model's own output.** The assistant turn is not optional. A
complaint about output the model can no longer see produces a second, different
wrong answer rather than a correction.

**Make the complaint actionable.** Pydantic's `str(error)` begins "1 validation
error for Ticket", which names neither the field nor the value. The complaint
needs the field path, the rule and what actually arrived:

```
- from_unit: Input should be 'celsius' or 'fahrenheit' (received "Celsius")
```

**Send the schema again.** The model is not working from the original request
any more; it is working from a conversation. Re-stating the contract costs a few
hundred tokens and saves a repair.

### A repair is not a retry

This is the part to get right, and it is where the reasoning from Part 01 pays
off.

Part 01's retry ladder re-sends **the same request** after a transport failure. A
429 is worth repeating because the next second may differ. That ladder has one
rule above all others: *classify, or do not retry* — an unclassified exception is
never retried, because retrying a 400 buys you four 400s.

A schema failure is on the other side of that line. Re-sending the identical
request would produce the identical invalid output, because nothing about the
request failed. The model did. So repair sends a **different** request, and it is
a different mechanism with a different name and a different counter:

| | Retry ladder | Repair loop |
|---|---|---|
| Triggered by | `TransientError` — 429, 5xx, timeout | validation failure |
| Sends | the same request | a different one |
| Fixes | a transient condition | the model's own mistake |
| Counted as | `attempts` | `repairs` |

Keeping the counters separate is not bookkeeping fussiness. Add them together
and neither number means anything: you cannot tell an unreliable network from an
unusable schema, and those have opposite fixes.

The mistake to avoid is repairing a rate limit. It costs a call to receive the
same 429, and worse, wrapping the transport error in a schema error throws away
the status code and the `Retry-After` that the ladder above needs.

### Bound it, and read the number

Every repair is a billed call. Two is a reasonable ceiling and the default here;
a third rarely helps.

More useful than the ceiling is the *rate*. If a schema needs a repair on one
call in fifty, the loop is doing its job. If it needs one on a third of calls,
the loop is hiding a bad schema behind a cost you have stopped noticing —
usually a missing enum, an unhelpfully named field, or a `description` written
for someone who already knows the answer.

The repair rate is a schema-quality metric. Tag repairs separately in your cost
ledger so it becomes a number rather than an impression.

## Errors are data, not exceptions

The same argument applies one level down, to the tools themselves.

A tool that raises on bad arguments ends the turn. A tool that *returns* the
failure gives the model something to act on:

```python
{
    "error": "arguments failed validation",
    "detail": "- from_unit: Input should be 'celsius' or 'fahrenheit' (received \"Celsius\")",
    "retry_hint": "call the tool again with arguments matching its schema",
}
```

That is a tool result like any other. The model reads it, sees what it did, and
calls again. Whether it *succeeds* depends on the model — a small one will
sometimes ignore the hint and give up, which is worth watching for rather than
assuming away.

Two limits on this, because the pattern is easy to over-apply. An error the
model cannot fix — a database down, a permission denied — should not come back as
a retry hint; say so plainly and let the turn end. And an unbounded
error-and-retry conversation is the doom loop Part 13 spends its length bounding.
One structured error is a recovery. Five is a bill.

## Measuring a schema, rather than arguing about it

Everything above is a claim about what makes a schema better, and Part 03 was
about not believing claims like that without evidence.

The good news is that tool selection is a classification task with clean ground
truth, which is the easiest thing in the world to evaluate: write questions,
write down which tool each one should reach for, and count. The eval set in this
part's worked example is twelve questions across four tools, which — by Part
03's own power table — is far too few to establish anything. It is a smoke test,
and it is labelled as one.

Two metrics are worth tracking once you have an eval worth the name:

**Selection accuracy.** Did it pick the right tool? Paired across two versions
of the spec, tested with McNemar, reported with an interval. Exactly the
machinery from Part 03, pointed at a different question.

**Repair rate.** What fraction of calls needed the model to be shown its own
error? This one is more useful than it sounds, because it needs no labelling at
all — it falls out of the loop you already run. A repair rate that climbs after
a schema change is a regression you can see the same day.

The trap here is the one Part 03 named: measuring on the questions you wrote
while designing the schema. Those questions are the schema's tuning set. Hold
some back.

## What to actually do

1. **Use the format constraint for a shape, tools for a decision.** Forcing a
   single tool to get JSON works and gives up the ability to decline.
2. **Write the description last but write it properly.** Say when to use the
   tool and when not to. It is the field that decides everything.
3. **Type the types, enum the closed sets, list the required, close the object.**
   Four properties, and `strict` is inert without the last two.
4. **Derive the schema from one definition.** A Pydantic model that produces the
   schema *and* validates the reply cannot drift from itself. Two hand-written
   copies will.
5. **Validate every reply, including constrained ones.** The constraint makes
   validation pass more often. It does not replace it.
6. **Repair with the error text, twice at most, and count it separately.**
7. **Return tool failures as data with a hint, not as exceptions** — and only
   when the model could plausibly act on them.
8. **Watch the repair rate.** It is a measurement of your schema, and Part 03
   gave you the arithmetic to say whether a change to it helped.

## What you have at the end

A `ToolSpec` that encodes for either provider, a `harden()` that closes a schema
so `strict` means something, and `call_structured()` — a validate-and-repair loop
that reports `attempts` and `repairs` as separate numbers because they are
separate things.

A schema linter with eight checks, including the two that need judgement: the
God Tool, and the pair of tools whose descriptions say the same thing.

And a v0.4 chat product that can call tools, where every tool goes through the
linter at startup and a spec that fails it does not load.

Next: the context window as a budget you have to manage rather than a limit you
occasionally hit — and prompt caching, which is the highest-leverage cost
technique in production and is implemented by nothing in the pool.
