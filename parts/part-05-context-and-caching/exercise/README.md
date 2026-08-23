# Exercise 05 — Make the budget bind

Sixty turns of support chat. An 8,192-token window, 1,024 of it reserved for the
reply. The conversation is **9,138 tokens**. Something has to give.

Five functions. Two of them pull against each other, and that is the point:
trimming keeps you inside the window, caching keeps you inside the budget, and
trimming from the front destroys the cache.

## What to build

Edit `starter.py`. Nothing calls a model.

| Function | Does |
|---|---|
| `measure(messages, system, tools)` | count everything that is actually sent |
| `legal_cuts(messages)` | where a boundary may fall without orphaning a tool result |
| `plan_trim(messages, ...)` | the **smallest** cut that brings the prompt inside budget |
| `audit_prefix(system, tools)` | five reasons a prefix will silently not cache |
| `cache_verdict(prefix_tokens, ...)` | does caching pay, and by how much |

`fixtures.py` holds the session, the prefixes and the record types. You do not
edit it.

## Six mistakes the grader is looking for

**Counting only the conversation.** The system prompt is sent every turn and is
not in your message list. Tool definitions are re-sent every turn too (Part 04).
On this session that is 9,006 → 9,049 → 9,138 tokens, and the gap scales with
the tool list rather than the chat.

**Taking the largest cut instead of the smallest.** Growing the cut from the
biggest allowed and returning the first fit also terminates. It threw away **52
of 60 turns to save 2,000 tokens** in the reference implementation, and it was
caught by running the demonstration rather than by reading the code. There is a
test named after it.

**Cutting between a tool call and its result.** Part 04 made that a hard error.
An arbitrary cut produces one about half the time.

**Trimming away the thing the conversation is about.** The order id is in turn 3
and never repeated. With `keep_first=2` it is one turn past the protected
opening, and it goes. `keep_first` is not a style preference.

**Treating "it has a marker" as "it is cached".** Below the model's minimum
prefix the marker is ignored with no error and no warning. The floor is per
model and **not monotonic**: 512 on Opus 5, 4,096 on Haiku 4.5.

**Treating a hit rate as a saving.** A breakpoint after volatile content writes
a fresh entry every request and reads none. Ten calls, 0% hit rate, 25% *more*
expensive than not caching. The only signal is the counterfactual.

## The arithmetic you need

```
uncached = calls * prefix * input_rate
cached   = prefix * write_rate + (calls - 1) * prefix * read_rate
```

Read is 0.1x. Write is 1.25x at a five-minute TTL and 2x at an hour, so
break-even is **2** calls at `"5m"` and **3** at `"1h"`. `spec_for(model,
path="frontier")` has all three rates and the floor.

## Run it

```bash
make grade PART=part-05-context-and-caching
```

Then see the whole thing measured end to end:

```bash
uv run python parts/part-05-context-and-caching/worked_example.py
```

And, if you have Ollama, against a window that really truncates:

```bash
FSLLM_PATH=local uv run python parts/part-05-context-and-caching/capstone/app.py
```

## Done when

The grader passes, and you can answer this: a session trims one turn off the
front every turn to stay comfortable, and its cache hit rate is zero. Nothing
errors. What is happening, and which of the two fixes is cheaper — trimming less
often, or trimming more at a time?

(They are the same fix.)
