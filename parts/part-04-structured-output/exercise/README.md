# Exercise 04 — Schema hardening under a weak model

You inherit four tools. A large model mostly copes with them. A small one mostly
does not.

```python
{
    "name": "process_data",
    "description": "Process data.",
    "parameters": {"type": "object", "properties": {"data": {"type": "string"}}},
}
```

Your job is in two halves: find the defects, and handle the ones no schema can
prevent.

## What to build

Edit `starter.py`. Nothing calls a model — the repair loop takes its caller as an
argument, which is why the grader runs offline in under a second.

| Function | Does |
|---|---|
| `lint_tools(specs)` | eight checks over a tool spec, seven per tool and one across the set |
| `should_repair(error)` | is this the model's mistake, or the transport's? |
| `repair_prompt(bad, complaint, schema)` | the user turn that asks for a fix |
| `call_with_repair(ask, parse, ...)` | the loop |
| `TOOLS` | the same four capabilities, hardened |

`fixtures.py` holds the bad spec, the record types and the scripted callers. You
do not edit it.

## The eight checks

Seven look at one tool: `VAGUE_DESCRIPTION`, `NO_DISAMBIGUATION`, `GOD_TOOL`,
`UNTYPED_PARAM`, `UNDESCRIBED_PARAM`, `NO_REQUIRED`, `OPEN_OBJECT`. The eighth,
`OVERLAPPING_TOOLS`, compares tools to each other — two tools can each be
perfectly written and still be impossible to choose between.

The God Tool check is the one with judgement in it, and the grader tests both
sides:

```python
lookup_order(query: string)     # GOD_TOOL — fits any question
lookup_order(order_id: string)  # fine
```

One unconstrained string either way. The name is the whole difference, which is
why the rule keys on `GENERIC_PARAMS` rather than on the type.

A linter that fires on everything gets switched off, so `CLEAN_TOOLS` must come
back empty and `AMBIGUOUS_TOOLS` must produce exactly one finding.

## Five mistakes the grader is looking for

Each has a test named after it.

**Repairing a rate limit.** This is the one that matters. A 429 is not the
model's mistake — re-asking it to try harder buys a second 429, and wrapping the
transport error in a schema error throws away the status code and the
`Retry-After` that the retry ladder above you needs. `should_repair` returns
`False` for every `ProviderError` and `True` for everything else.

**Sending only the complaint.** The repair needs *two* turns: an assistant turn
replaying the bad output, then the user turn asking for a fix. A complaint about
output the model can no longer see produces a second, different wrong answer.

**Re-sending the original request.** If the second request equals the first, the
model has been asked to make the same mistake again. The grader compares them.

**Putting the bad output in the repair prompt.** It belongs in the assistant
turn, which is where the model's own words go. The grader checks it is not in
both.

**An unbounded loop.** Every repair is a billed call. After `max_repairs`, raise
`GaveUp` with the complaints and the last output — losing them means the failure
cannot be diagnosed afterwards.

## Then harden the spec

Four capabilities, from `fixtures.REQUIRED_CAPABILITIES`:

```
summarize_table     rows, operation           <- the God Tool, bounded
convert_temperature value, from_unit
lookup_order        order_id
notify_customer     order_id, body, channel
```

`process_data` is not deleted. It is *bounded* — same capability, reachable for
one kind of question. `fixtures.ENUM_PARAMETERS` and `fixtures.NUMERIC_PARAMETERS`
say which parameters have closed sets and which are numbers; the grader checks
both, independently of your linter, so you cannot pass by writing a lenient one.

`ToolSpec.from_model(name, description, PydanticModel)` derives the schema from a
model, which is what you would ship. Writing the JSON Schema by hand is also fine
and is more instructive once — `solution.py` does it that way so every property
under test is visible in one place.

## Run it

```bash
make grade PART=part-04-structured-output
```

Then watch the loop and the wire formats:

```bash
uv run python parts/part-04-structured-output/worked_example.py
```

And, if you have Ollama, the measurement this is all for:

```bash
FSLLM_PATH=local uv run python -c "
import sys; sys.path.insert(0, 'parts/part-04-structured-output')
from worked_example import BAD_TOOLS, GOOD_TOOLS, score_toolset
print('bad ', score_toolset(BAD_TOOLS)[:2])
print('good', score_toolset(GOOD_TOOLS)[:2])
"
```

Twelve cases is a smoke test, not an eval — Part 03's power table says so. It
will catch a spec that is broken; it will not establish that yours is better.

## Done when

The grader passes, and you can say why this fails:

```python
except Exception as error:
    complaints.append(str(error))
    turns.append(Message("user", repair_prompt(...)))
```

Two things are wrong with it, and one of them costs money on every rate limit.
