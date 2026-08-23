% Context engineering and prompt caching
% Part 05 · Stage 1 — Talking to models
% Cognimata · Fullstack LLM Engineering

## The window was never the constraint

Every capstone so far ended the same way: *history grows without bound.*

- Running out of window is the **least** interesting failure
- The API is stateless, so every turn **re-sends everything**
- Prompt tokens grow linearly with turns; the bill grows with the **square**

Trimming keeps you inside the window. Caching keeps you inside the budget.
Trimming destroys the cache.

## Measure it, or you are guessing

| Path | Before the call | After |
|---|---|---|
| frontier | exact, `count_tokens` | exact, from `usage` |
| local | an estimate | exact, from `usage` |
| fake | an estimate | exact, from `usage` |

::: notes
`TokenCount.exact` says which you got. Code that needs a measurement can check;
code that needs a gate can ignore it. What nothing can do is receive a guess
believing it is a measurement. Do not reach for tiktoken — it is OpenAI's
tokenizer and undercounts Claude by 15–20% on prose, more on code.
:::

## Count everything that is sent

- The conversation
- The **system prompt** — not in your message list
- The **tool definitions** — re-sent every turn (Part 04)

On this part's session: 9,006 → 9,049 → **9,138** tokens.

That gap is one tool. It scales with the tool list, not the chat, so a
twenty-tool agent is under by thousands on every turn.

## What actually fills a window

| Turn | Role | Chars | Share |
|---|---|---|---|
| 8 | user | 11,935 | 33% |
| 6 | user | 2,697 | 7% |
| 4 | user | 1,601 | 4% |
| 53 | assistant | 520 | 1% |

::: notes
Three pasted artefacts are 45% of the session; the other 57 turns are 55%. A
confirmation email, a tracking history, and a whole prior transcript the
customer pasted because nothing had carried over. "Summarise the conversation"
is usually the wrong instinct — the conversation is not the problem.
:::

# Making it fit

## Three things to do with a turn

- **Keep it** — free, until it isn't
- **Drop it** — free, and the information is gone
- **Compact it** — costs a model call, keeps a lossy version

Default: keep the ends, drop the middle. The extremes carry the task and the
current thread, and the middle is where models attend worst anyway.

## Take the smallest cut that works

Grow the cut from the smallest that could help. Stop at the first that fits.

The reference implementation got this backwards and threw away
**52 of 60 turns to save 2,000 tokens**.

Caught by running the demonstration and reading the output — not by reading
the code. The grader has a test named after it.

## Neither strategy is right

| Strategy | Order id | Callback |
|---|---|---|
| drop the middle | no | yes |
| compact the middle | yes | yes |
| drop, `keep_first=4` | yes | yes |

::: notes
The order id is in turn 3 and never repeated; a callback commitment sits at
turn 31. Dropping loses the id — one turn past the protected opening.
Compaction keeps it because the summary happened to carry it, which is not a
guarantee. Row three is the real fix: protect one more turn.
:::

## A cut cannot orphan a tool result

```
cut at 0: legal
cut at 1: legal
cut at 2: ILLEGAL -- the call is gone
cut at 3: legal
```

Part 04 made an orphan `tool_result` a hard error. An arbitrary cut produces
one about half the time, so `fit()` computes the legal boundaries first.

## Four failures that are not about size

- **Poisoning** — a hallucination becomes context and is then cited as fact
- **Distraction** — history drowns the request, *before* the window is full
- **Confusion** — too many tools; accuracy falls past ~20
- **Clash** — turn 4 said economy, turn 30 said business, both are live

::: notes
Taxonomy from Microsoft's agents course. Worth adding: three of the four are
made worse by the naive fix for the fourth. Keep everything and you guarantee
distraction; trim hard and you create clash, because the superseding turn is
exactly what a summariser flattens.
:::

## Compaction is a prompt

```
Summarise in three sentences. Keep every order id,
every commitment made, and every open question.
Drop pleasantries.
```

- Name what must **survive**, or the summary drops the order number
- It is lossy and it **compounds** — compact from the original, not the summary
- A dropped turn is only gone if you throw it away

# Prompt caching

## The one property everything follows from

**The cache is a prefix match on exact bytes.**

Render order is `tools` → `system` → `messages`.

- Change one byte at position N, every breakpoint at or after N misses
- So caching is mostly about **ordering**, not markers
- Stable content first, volatile last, and the markers fall out

## The arithmetic

| Calls | Uncached | Cached (5m) | Saved |
|---|---|---|---|
| 1 | $0.0600 | $0.0750 | −$0.0150 |
| 2 | $0.1200 | $0.0810 | +$0.0390 |
| 10 | $0.6000 | $0.1290 | +$0.4710 |
| 50 | $3.0000 | $0.3690 | +$2.6310 |

::: notes
12,000-token prefix at Opus 5 rates. Read 0.1x, write 1.25x at 5m and 2x at 1h.
Break-even is two calls at five minutes, three at an hour. One call always
loses. Fifty saves 88%.
:::

## Failure one: too short, and silent

| Model | Minimum prefix |
|---|---|
| Opus 5, Fable 5 | 512 |
| Opus 4.8, Sonnet 5, Sonnet 4.6 | 1,024 |
| Opus 4.7 | 2,048 |
| Opus 4.6, Haiku 4.5 | 4,096 |

::: notes
Not monotonic across generations. A 3,000-token prefix caches on Opus 5 and
silently does not on Opus 4.6 — same prompt, same code, no error either way.
That is why the floor lives in ModelSpec.cache_min_tokens beside the other
capabilities, and why CachePolicy.check() refuses rather than pretending.
:::

## Failure two: written, never read

| Strategy | Hit rate | Cost | vs no cache |
|---|---|---|---|
| no cache | 0% | $0.6475 | — |
| stable prefix | 89% | $0.1765 | saved $0.4710 |
| volatile prefix | 0% | $0.7975 | **cost $0.1500** |

::: notes
The third row is 25% more expensive than not caching, and nothing raises. A hit
rate on its own cannot tell a cache that is working from one that is only busy —
which is why CacheReport prices the counterfactual.
:::

## What breaks a prefix

| Pattern | Why |
|---|---|
| `date.today()` in the system prompt | Changes daily at best |
| A session id early in the prompt | Every request is unique |
| `json.dumps` without `sort_keys` | Order is not stable |
| `if vip: system += ...` | Each combination is its own prefix |
| `tools=build_tools(user)` | Tools render at position 0 |

::: notes
None of these raise. The exercise is the linter that finds them. Note the
escape hatch: on Opus 5 and 4.8 a mid-conversation role:"system" message injects
an operator instruction *after* the cached prefix instead of editing the system
prompt ahead of it.
:::

## Where the two halves collide

| Cadence | Writes | Reads | Cost over 20 turns |
|---|---|---|---|
| trim every turn | 20 | 0 | $1.0950 |
| trim every 5th | 4 | 16 | $0.3590 |
| trim every 10th | 2 | 18 | $0.2670 |

::: notes
Same policy, three cadences, fourfold difference. Trimming one turn whenever you
can is the worst of both — a comfortable window and a full cache write every
turn. Trim rarely, in large steps. That is why fit() takes the smallest cut
that *works* rather than the smallest cut possible.
:::

## What to actually do

1. Count the conversation, the system prompt **and** the tools
2. Reserve room for the reply
3. Protect both ends — `keep_first` guards the identifiers
4. Compact the blob, drop the pleasantries
5. Never cut where a tool result loses its call
6. **Freeze the prefix** — worth more than any marker
7. Check the floor, then read `cache_read_input_tokens` to confirm
8. Trim rarely and in large steps

## v0

A metered, multi-turn chat product that:

- measures its own context and **refuses to overflow it**
- trims on a **cadence**, not every turn
- says at the end what caching saved, and what it cost

Next: Stage 2 — your own data. Ingestion, chunking, embeddings, and retrieval
built the way it fails before it is built the way it works.
