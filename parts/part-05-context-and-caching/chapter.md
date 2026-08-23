---
title: "Context engineering and prompt caching"
subtitle: "Part 05 · Stage 1 — Talking to models"
author: "Cognimata · Fullstack LLM Engineering"
---

# The window was never the constraint

Every capstone in this curriculum has ended with the same admission. v0.1:
*history grows without bound.* v0.2: *still deliberate, still Part 05.* v0.3 and
v0.4 said it again. This is Part 05.

The reason it kept being deferred is that the obvious version of the problem —
running out of window — is the least interesting one, and on a model with a
million-token context it barely happens. The interesting version is that the API
is stateless, so **every turn re-sends the whole conversation**, and a bill that
grows with the square of the turn count arrives long before an error does.

Both halves have to be handled, and they pull against each other. Trimming keeps
you inside the window. Caching keeps you inside the budget. Trimming from the
front destroys the cache. Getting each right in isolation is easy; noticing they
interact is the part.

Twelve hours, and the free path is where it bites hardest: an 8k local window
binds within an afternoon, and a hard truncation is a much better teacher than
an abstraction.

## Measure it, or you are guessing

Part 01 shipped `estimate_tokens` — characters over four — and quarantined it to
one job: pricing the worst case before a call, where being wrong in the safe
direction is fine. Part 02 named the distinction: *a number that only has to be
conservative and a number that has to be right are different numbers, and
conflating them is how a budget silently stops working.*

Managing a window needs the second kind. Only one of the three paths can give it
to you:

| Path | Before the call | After the call |
|---|---|---|
| frontier | exact, via `count_tokens` | exact, from `usage` |
| local | an estimate | exact, from `usage` |
| fake | an estimate | exact, from `usage` |

So `count_tokens()` returns a `TokenCount` that says which it was. Code that
needs a measurement can check `.exact`; code that only needs a gate can ignore
it. What nothing can do is receive a guess believing it is a measurement.

Two practical notes. The frontier count is a real HTTP request — free, but not
free of latency, so count when the answer changes a decision rather than on
every turn. And on the local path, `usage.prompt_tokens` after a call is exact,
which is enough to *calibrate*: feed a handful of completions and their prompts
to `calibrate()` and you get a characters-per-token ratio fitted to your model
and your text. Four is right for English prose and badly wrong for code.

**Do not reach for `tiktoken`.** It is OpenAI's tokenizer. It undercounts Claude
by roughly 15–20% on prose and considerably more on code, and the notebook this
part adapts uses it throughout.

### Count everything that is sent

The most common measurement bug is not inaccuracy, it is omission. Three things
go on the wire and people count one:

- the conversation,
- the **system prompt**, which is not in your message list,
- the **tool definitions**, which Part 04 established are re-sent every single
  turn.

On the session this part measures, the conversation alone is 9,006 tokens; with
the system prompt it is 9,049; with one tool definition it is 9,138. One tool.
The gap scales with the size of the tool list, not with the length of the chat,
so a twenty-tool agent is under by four or five thousand tokens on every turn.

## What actually fills a window

Here is the shape of a real 60-turn support session, by turn size:

| Turn | Role | Chars | Share |
|---|---|---|---|
| 8 | user | 11,935 | 33% |
| 6 | user | 2,697 | 7% |
| 4 | user | 1,601 | 4% |
| 53 | assistant | 520 | 1% |

The three largest turns are 45% of the session. The other fifty-seven are the
remaining 55%.

Those three turns are things somebody pasted: a confirmation email, a tracking
history, and the entire transcript of a previous conversation, pasted in because
nothing had carried over. That is the ordinary shape of a long session, and it
is why "summarise the conversation" is usually the wrong instinct. The
conversation is not the problem. One blob is.

## Three things to do with a turn

**Keep it.** Free, until it isn't.

**Drop it.** Free, and the information is gone. Correct for the eleventh
"thanks"; wrong for the turn where the customer gave you their order number.

**Compact it.** Replace a span with a summary. Costs a model call and keeps a
lossy version. Worth it exactly when the span was long and the gist is small —
which is to say, worth it on the pasted blob and not on the pleasantries.

The default policy in this part's harness is **keep the ends, drop the middle**.
The extremes carry most of the value: the opening establishes the task and the
recent turns carry the current thread. It is also where models attend best — the
"lost in the middle" effect makes the middle simultaneously the cheapest thing
to lose and the least reliably used.

### Take the smallest cut that works

`fit()` grows the cut one turn at a time from the smallest that could help and
stops at the first that fits.

That sounds obvious and the reference implementation got it backwards. Growing
the cut from the *largest* allowed and returning the first fit also terminates,
and on this session it threw away **52 of 60 turns to save 2,000 tokens**. It
was caught by running the demonstration and reading the output, not by reading
the code. The grader for this part has a test named after it.

### Neither strategy is right

The session is built so that both fail. The order id arrives in turn 3 and is
never repeated; a callback commitment sits around turn 31. Run both policies at
the default `keep_first=2`:

| Strategy | Order id kept | Callback kept |
|---|---|---|
| drop the middle | no | yes |
| compact the middle | yes | yes |
| drop, `keep_first=4` | yes | yes |

Dropping loses the order id, because it sits one turn past the protected
opening. Compaction keeps it, because the summary happened to carry it forward —
*happened to*, which is not a guarantee you can build on.

The third row is the fix that is neither: protect one more turn. `keep_first` is
not a style preference. It is what stops a session forgetting the single
identifier the whole conversation is about.

### A cut cannot orphan a tool result

Part 04 made a `tool_result` referring to a call the provider has no record of a
hard error. Trimming at an arbitrary index produces one about half the time, so
`fit()` computes the legal boundaries first and only cuts there.

```
cut at 0: legal    survivors: [user, assistant, tool, assistant]
cut at 1: legal    survivors: [assistant, tool, assistant]
cut at 2: ILLEGAL  survivors: [tool, assistant]      # the call is gone
cut at 3: legal    survivors: [assistant]
```

This is the kind of constraint that only shows up once tools exist, which is why
it could not have been written in Part 02.

## Four ways context goes wrong that are not about size

Running out of room is the failure everyone plans for. These four are the ones
that actually degrade an agent, and all of them happen well inside the window.

**Poisoning.** A hallucination enters the context and is then referenced as
fact. The model invented a direct flight that does not exist; that flight is now
in the history; every subsequent turn plans around it. The fix is validation at
the point of entry rather than correction afterwards — check a claim before it
becomes context, and quarantine it if it fails. Correcting it later does not
help much, because the wrong version is still in the transcript.

**Distraction.** The context grows large enough that the model attends to
accumulated history instead of the current request. Ask for a cheap flight for
next month after forty turns about a backpacking trip two years ago, and you get
questions about backpacking gear. Note that this begins *before* the window is
full — it is not an overflow, it is a signal-to-noise problem, and compaction is
the answer precisely because it raises the ratio rather than the ceiling.

**Confusion.** Too many tools, and the model picks a bad one. Part 04 put a
number on it: past roughly twenty tools, selection accuracy falls. Smaller
models are markedly worse. The fix is a smaller loadout, not a longer
description — and Part 15 makes the loadout dynamic.

**Clash.** Two turns contradict each other and both are still in the context.
The user said economy on turn 4 and business on turn 30; both instructions are
live. This one is the argument for *pruning* over pure appending: when a new
instruction supersedes an old one, the old one should leave, not merely be
outvoted by recency.

The taxonomy is Microsoft's, from their agents course. What is worth adding to
it is that three of the four are made *worse* by the naive fix for the fourth.
Keeping everything avoids clash and guarantees distraction. Aggressive trimming
avoids distraction and creates clash, because the turn that superseded the old
instruction is exactly the kind of short, recent-looking turn a summariser
flattens. There is no policy that is safe by default; there is only a policy you
chose knowingly.

## Compaction, done properly

Compaction is a model call, which means it is a prompt, which means everything
Part 03 said applies to it.

A summariser told to "summarise the conversation" will produce something fluent
and drop the order number. The instruction has to name what must survive:

```python
"Summarise this support conversation in three sentences. Keep every"

"order id, every commitment made, and every open question. Drop "
"pleasantries."
```

Three specific classes of thing, because those are the three that cost you when
they go: an identifier you can no longer look up, a promise you no longer know
you made, and a question you never went back to.

Three further properties worth designing in.

**Compaction is lossy and compounds.** Summarising a summary loses more, and by
the third round the text is confident and largely fictional. If you compact
repeatedly, compact from the *original* span each time rather than from the
previous summary — which means keeping the original somewhere, which is the next
point.

**A dropped turn is only gone if you throw it away.** `Fitted.dropped` hands the
removed turns back rather than discarding them, so a session can archive them.
That archive is what makes compaction recoverable and what Part 22 turns into
durable memory.

**Progressive levels beat a single summary.** The source this part adapts models
memory at four levels of compression — full text, key points, one sentence, tags
— and retrieves at whichever level the question needs. That is more machinery
than a chat session justifies, and it is the right shape once memory outlives
the conversation. Parts 22 and 23 build it.

### The scratchpad

The other move is not to compress the context but to get things out of it.

A scratchpad is a structured note the agent writes to and reads from, living
outside the transcript: user preferences, decisions taken, tasks completed. It
does not grow the prompt, it does not get summarised into vagueness, and
critically it can be *edited* — a preference that changes is overwritten rather
than contradicted.

That last property is the answer to clash. A transcript can only append; a
scratchpad can update. When the customer changes their mind about economy versus
business, the scratchpad has one value and the transcript has two.

For a chat product the scratchpad is a dozen lines of state you re-render into
the prompt each turn. Keep it short, keep it sorted, and keep it *after* the
cached prefix — a scratchpad interpolated into the system prompt invalidates the
cache on every edit, which is a good idea implemented into a bill.

## Prompt caching

The single highest-leverage cost technique in production, and implemented by
nothing in the forty-one repositories this curriculum audits — one has prose
about it and two diagrams.

Everything follows from one property: **the cache is a prefix match on exact
bytes**, and the render order is `tools` → `system` → `messages`. Change one byte
at position N and every breakpoint at or after N misses.

That makes caching mostly a question of *ordering*, not of markers. Stable
content first, volatile content last, and the markers fall out. Put a timestamp
in the system prompt and no marker anywhere will save you.

### The arithmetic

A cache read costs 0.1× the input rate. A write costs 1.25× at the default
five-minute TTL, or 2× at an hour.

```
uncached = calls * prefix * input_rate
cached   = prefix * write_rate
         + (calls - 1) * prefix * read_rate
```

Break-even is therefore **two calls** at five minutes (1.25 + 0.1 against 2.0)
and **three** at an hour (2.0 + 0.2 against 3.0). The hour is for bursty traffic
with gaps between bursts, not for higher volume.

On a 12,000-token prefix at Opus 5 rates:

| Calls | Uncached | Cached (5m) | Saved |
|---|---|---|---|
| 1 | $0.0600 | $0.0750 | −$0.0150 |
| 2 | $0.1200 | $0.0810 | +$0.0390 |
| 10 | $0.6000 | $0.1290 | +$0.4710 |
| 50 | $3.0000 | $0.3690 | +$2.6310 |

One call always loses. Fifty saves 88%.

### Failure one: too short to cache

Below the model's minimum prefix, a `cache_control` marker is ignored. No error,
no warning, and `cache_creation_input_tokens` comes back zero.

The minimum is per model, and it is **not monotonic across generations**:

| Model | Minimum |
|---|---|
| Claude Opus 5, Fable 5 | 512 |
| Opus 4.8, Sonnet 5, Sonnet 4.6 | 1,024 |
| Opus 4.7 | 2,048 |
| Opus 4.6, Haiku 4.5 | 4,096 |

A 3,000-token prefix caches on Opus 5 and silently does not on Opus 4.6 — same
prompt, same code, opposite outcome, no error either way. That is why the floor
lives in `ModelSpec.cache_min_tokens` beside the other capabilities rather than
in somebody's head, and why `CachePolicy.check()` refuses rather than letting a
"cached" call quietly not be.

(Part 03 gave this figure as "around 1,024" for every model. The conclusion there
still held — a 200-token router prompt is under every floor — but the number was
wrong for the default model, and it is corrected in that chapter now.)

### Failure two: written but never read

A breakpoint placed after content that changes every request writes a fresh
entry every time and reads none of them. Ten calls over a 12,000-token prefix:

| Strategy | Hit rate | Cost | vs. no cache |
|---|---|---|---|
| no cache | 0% | $0.6475 | — |
| stable prefix | 89% | $0.1765 | saved $0.4710 |
| volatile prefix | 0% | $0.7975 | **cost $0.1500** |

The third row is 25% more expensive than not caching at all, and nothing about
it raises. This is why `CacheReport` prices the counterfactual: a hit rate on its
own cannot distinguish a cache that is working from one that is only busy.

### What breaks a prefix

None of these raise. All of them sit in the prefix, so all of them invalidate
everything after.

| Pattern | Why |
|---|---|
| `f"Today is {date.today()}"` in the system prompt | Changes daily at best, per-request at worst |
| A session or request id early in the prompt | Every request is a unique prefix |
| `json.dumps(config)` without `sort_keys=True` | Insertion order is not stable across deployments |
| `if vip: system += ...` | Every flag combination is its own prefix |
| `tools=build_tools(user)` | Tools render at position 0; nothing caches across users |
| Reordering the tool list | Same — position 0 invalidates everything |

The exercise for this part is the linter that finds them.

One correction worth knowing, because it changes the advice: **not every change
invalidates everything.** Tool definitions and the model are the two that force a
full rebuild. Changing `tool_choice`, toggling thinking, or adding an image
invalidates the messages cache but leaves tools and system intact. And on Opus 5
and Opus 4.8 a mid-conversation `{"role": "system"}` message lets you inject an
operator instruction *after* the cached prefix instead of editing the system
prompt ahead of it — which is the difference between one invalidation and none.

### Two smaller things worth knowing

**Pre-warming.** A `max_tokens: 0` request runs prefill and writes the cache
without generating anything, returning immediately with empty content and a
populated usage block. Sending one at startup takes the cache-miss latency off
the first real request. Useful when the first request is a user waiting.

**The twenty-block lookback.** Each breakpoint searches backward at most twenty
content blocks for a prior cache entry. An agentic turn with many tool calls can
easily add more than twenty blocks, at which point the next request's breakpoint
does not find the previous one and silently misses. If a long tool-using turn
stops showing cache reads, this is usually why; the fix is an intermediate
breakpoint every dozen or so blocks.

**Parallel requests cannot read each other's writes.** A cache entry becomes
readable only once the first response begins streaming. Fire ten identical-prefix
requests at once and all ten pay full price. Send one, wait for the first token,
then fan out.

## Where the two halves collide

Trimming keeps you inside the window. Caching keeps you inside the budget. And
because the cache is a prefix match, **a trim invalidates everything cached from
the cut onward**.

So the cadence matters more than the policy. Twenty turns over an 8,000-token
prefix:

| Cadence | Writes | Reads | Cost |
|---|---|---|---|
| trim every turn | 20 | 0 | $1.0950 |
| trim every 5th turn | 4 | 16 | $0.3590 |
| trim every 10th turn | 2 | 18 | $0.2670 |

Same policy, three cadences, a fourfold difference. Trimming one turn off
whenever you can is the worst of both: it keeps the window comfortable and pays
a full cache write every single turn.

The rule that follows: **trim rarely, in large steps.** Let the prompt grow until
it genuinely needs cutting, then cut enough that it will not need cutting again
for a while. That is the opposite of what a naive sliding window does, and it is
the reason `fit()` takes the smallest cut *that works* rather than the smallest
cut possible.

## What to actually do

1. **Count what is sent** — conversation, system prompt, tool definitions. Check
   `.exact` before treating a count as a measurement.
2. **Reserve room for the reply.** A window filled to the brim with prompt has
   nowhere to put an answer, and the error names `max_tokens` rather than your
   history.
3. **Protect both ends.** `keep_first` guards the identifiers the session is
   about; `keep_last` guards the current thread.
4. **Compact the blob, drop the pleasantries.** They are different problems and
   the same policy handles them badly.
5. **Never cut where a tool result loses its call.**
6. **Freeze the prefix.** No dates, no ids, no conditionals, sorted JSON, sorted
   tools. This is worth more than any marker placement.
7. **Cache the tools and the system prompt together** — one breakpoint on the
   last system block covers both.
8. **Check the floor before you claim to be caching**, and read
   `cache_read_input_tokens` afterwards to confirm you were.
9. **Trim rarely and in large steps.** Every trim is a cache write.

## What you have at the end

`count_tokens()` that is exact where exactness is available and says so where it
is not. `fit()` that trims to a budget without orphaning a tool result and takes
the cheapest cut that works. `CachePolicy` that refuses to pretend, and
`CacheReport` that prices the counterfactual instead of reporting a hit rate.

A schema linter's cousin: an audit that finds the six things that silently stop
a prefix caching.

And **v0** — the milestone this stage has been building toward. A metered,
multi-turn chat product that measures its own context, refuses to overflow it,
trims on a cadence rather than every turn, and can say at the end of a session
what caching saved and what it cost.

Next: Stage 2, and the thing that makes context worth managing in the first
place — your own data. Ingestion, chunking, embeddings, and retrieval built the
way it fails before it is built the way it works.
