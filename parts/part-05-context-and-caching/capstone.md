# Capstone increment — v0.4 → v0.5

**Milestone reached: v0 — a metered, multi-turn chat product.**

Code: [`capstone/app.py`](capstone/app.py)

```bash
FSLLM_PATH=local uv run python parts/part-05-context-and-caching/capstone/app.py
FSLLM_PATH=fake  uv run python parts/part-05-context-and-caching/capstone/app.py --demo
```

## What changed

| | v0.4 (Part 04) | v0.5 |
|---|---|---|
| History | grew without bound | measured every turn, trimmed on a cadence |
| Dropped turns | n/a | archived, not discarded |
| Tool list | as written | **sorted**, and refused if not |
| System prompt | a string | a module constant, frozen on purpose |
| Caching | none | tools + system, checked against the model's floor |
| Reporting | cost | cost, context, and what caching saved |

```diff
 def ask(self, prompt: str) -> Completion:
     self.history.append(Message("user", prompt))
+    self._maybe_trim()
     for hop in range(MAX_TOOL_HOPS + 1):
         completion = llm_call(
             self.history,
             system=self.system,
             tools=self.tools,
+            cache=self.cache,
             ...
```

## The decision worth defending

`_maybe_trim()` has two conditions, and the second is the interesting one:

```python
crowded = self.tokens > self.policy.prompt_budget * HEADROOM
if not crowded:
    return
if self.turns_since_trim < TRIM_EVERY and self.tokens <= self.policy.prompt_budget:
    return
```

The first is ordinary: trim at 85% rather than at 100%, so the turn that
discovers the problem is not the turn that fails.

The second says **do not trim just because you could**. Every trim rewrites the
prompt from the cut onward, so every trim is a full cache write. The chapter's
cadence table puts numbers on it — over twenty turns on an 8,000-token prefix:

| Cadence | Writes | Reads | Cost |
|---|---|---|---|
| trim every turn | 20 | 0 | $1.0950 |
| trim every 5th | 4 | 16 | $0.3590 |
| trim every 10th | 2 | 18 | $0.2670 |

Same policy, fourfold difference. A session that shaves one turn off whenever it
can has a comfortable window and pays the write premium forever.

The escape hatch matters too: the cadence check is skipped when the prompt is
genuinely over budget. Cadence is an optimisation, not a reason to send a
request that will fail.

## Why the tool list is sorted at import

```python
TOOLS: list[ToolSpec] = sorted(_TOOLS, key=lambda t: t.name)
```

Tools render at position 0, ahead of the system prompt. Two requests offering
the same tools in a different order share no prefix at all — so a tool list built
from a `set`, a dict iteration, or a plugin registry caches nothing, with a 0%
hit rate as the only symptom.

`check_prefix()` refuses to start on an unsorted list. That is a stronger stance
than the two notes it prints instead of raising:

- **on the local path**, caching is simply unavailable, so it says so and turns
  the policy off rather than pretending;
- **below the model's floor**, a marker would be ignored silently, so it says
  that too and turns the policy off.

Neither of those is a defect in the code. An unsorted tool list is.

## The system prompt is a module constant

Not a template, not built per request, no date, no user id. That is the whole
technique: the prefix has to be byte-identical between requests or none of the
rest matters.

It is also the constraint people find most annoying, because injecting "today is
Tuesday" into the system prompt is so natural. The answer is to put dynamic
context *after* the cached prefix — in a message rather than in `system` — which
on Opus 5 and Opus 4.8 can even be a `{"role": "system"}` message that keeps the
operator channel without touching the prefix.

## A dropped turn is archived, not lost

```python
self.archived.extend(fitted.dropped)
```

`/archive` shows them. Nothing in v0.5 reads them back — that is Part 22, where
the archive becomes durable memory with retrieval over it. What v0.5 establishes
is that trimming is a *move*, not a delete, and the code that trims should not
be the code that decides the turn is worthless.

## What v0 actually is

Five parts in, the product:

- runs identically on a laptop with no key and on Claude with a budget (Part 01)
- refuses a sampling parameter the model removed, at startup (Part 02)
- carries a versioned system prompt with recorded evidence (Part 03)
- calls tools whose schemas are linted before they load (Part 04)
- measures its own context, trims on a cadence, and reports what caching saved
  (Part 05)

That is the v0 milestone, and it is a genuinely defensible chat product: metered,
bounded, and honest about what it does not know.

## What it still does badly

It knows nothing except the conversation. Every fact it can offer came from the
user or from a tool it was handed. It cannot read a document, cannot answer from
your data, and has no way to say "I don't know, but here is where to look".

That is Stage 2, and it is the largest stage in the curriculum for a reason.

## Try this

```bash
FSLLM_PATH=fake uv run python parts/part-05-context-and-caching/capstone/app.py --demo
```

Then interactively:

```
you> /context
you> /tools
you> where is order ORD-4417?
you> /cache
you> /trim
you> /archive
```

## Done when

`--demo` loads a 9,281-token session into an 8,192-token window, trims it inside
budget in one step, keeps `ORD-4417`, and refuses an unsorted tool list with a
reason; and a live session's closing lines report the context bar and the cache
counterfactual rather than only the cost.
