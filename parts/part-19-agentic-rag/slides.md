% Part 19 — Agentic RAG: retrieval as a decision
% Fullstack LLM Engineering

# The table nobody has

## We have had agentic RAG since Part 13

- `search_docs` is a tool the model may choose
- that **is** retrieval as a decision
- nothing since has asked what the choice buys
- 41 audited repos, zero measure it against single-shot

::: notes
The primary source for this part is a good production service: guardrail,
grader, rewriter, attempt cap checked before the request is built. What is
missing everywhere is a table with both arms in it.
:::

## An accuracy claim has a shelf life

| class | moved by a checkpoint? |
|---|---|
| arithmetic | no — before a token |
| measured | no — retriever only |
| fixture | it is a fact about a file |

::: notes
"The agent retrieved better" is accuracy, and accuracy moves when a vendor
ships. Three of the four things measured here need no model at all, which is
where the weight goes.
:::

# Four decisions

## Three of them are made silently

| point | the question |
|---|---|
| `scope` | answer this turn at all? |
| `retrieve` | does it need retrieval? |
| `enough` | does this context answer? |
| `again` | once more, or stop? |

::: notes
A pipeline that always retrieves has answered `retrieve` with "yes, always"
and never written the classifier down, so nobody has measured how often it is
wrong. Six of thirty turns here need nothing from the corpus.
:::

## Retrieving anyway is not free

- 6 turns need nothing from the corpus
- 30 passages fetched, 11,414 characters of prompt
- none of it read, because none of it says anything
- a decision nobody wrote down is one nobody measured

# Before the loop exists

## Part 10's rule, restated

| class | n | share |
|---|---|---|
| already | 13 | 0.542 |
| reachable | 6 | 0.250 |
| unreachable | 5 | 0.208 |

::: notes
A reranker is worth exactly the headroom the retriever left it, and so is a
second retrieval. This is a property of the corpus, computable before the loop
is written. If it is zero the budget is free money.
:::

## And most of the headroom is not the loop's

- ceiling is **0.250** of the set
- one retrieval at twice the depth reaches **4 of the 6**
- for one call instead of four
- half of Part 12's joins answer at `k=5` on hybrid

::: notes
A question's class is a property of the corpus AND of k. Part 12 needed a graph
for twelve two-hop questions; six of them are answered by one hybrid retrieval
here. The set records the k it was labelled at.
:::

# The grader

## It is a classifier. Read the kappa.

| grader | acc | kappa | FA rate |
|---|---|---|---|
| always-relevant | 0.352 | +0.000 | 1.000 |
| never-relevant | 0.648 | +0.000 | 0.000 |
| length | 0.370 | +0.020 | 0.971 |
| overlap | 0.519 | +0.196 | 0.743 |
| oracle | 0.981 | +0.960 | 0.029 |

::: notes
Two rows are constants and both are shipped. `always-relevant` IS single-shot
RAG. The ceiling is 0.981, not 1.000 — the oracle is handed the gold fact and
still fails a trap, because a lexical check does not read subjects.
:::

## The audited fallback, from its own code

```
except Exception as e:
    logger.error(f"grading failed: {e}")
    is_relevant = len(context.strip()) > 50

```

- fifty characters is nine words
- so it is `always-relevant` for any real retrieval
- a broken grader silently becomes single-shot RAG
- and `except Exception` classifies no fault at all

## Two errors, two prices

- **false reject** buys one trip round the loop
- **false accept** buys a wrong answer
- a confusion matrix has no units until you add them
- `GradeCost.wrong` defaults to **zero**, on purpose

::: notes
A default that made one error direction free would be the flattering reading
again, and the arithmetic would always recommend the grader that never rejects.
Only you know what a wrong answer costs.
:::

# The line nobody names

## Replace, or accumulate?

| policy | held | whole | sent |
|---|---|---|---|
| replace | 1.000 | 0.833 | 15.0 |
| accumulate | 1.000 | 1.000 | 22.0 |

::: notes
The audited loop replaces: `get_latest_context` walks backwards for the newest
tool message, while `add_messages` keeps every attempt in state. So it pays to
store passages nothing reads.
:::

## Right, and ungrounded

- a two-hop question names one thing, asks about another
- replace answers from the second hop alone
- the figure is correct; nothing ties it to the question
- Part 10's `cite.verify`, drawn before the reader runs

::: notes
On "which certification covers the Northgate Monitor Arm Dual", the replacing
loop answers from a context that never mentions the monitor arm. Neither policy
is wrong. Not knowing which one you shipped is.
:::

# Five arms, one corpus

## The third refusal column

| arm | held | calls | sent | budget |
|---|---|---|---|---|
| single k=5 | 0.542 | 1.00 | 5.00 | 5 |
| single k=10 | 0.708 | 1.00 | 10.00 | 10 |
| loop replace | 0.792 | 2.92 | 12.29 | 10 |
| loop accum. | 0.792 | 2.92 | 14.04 | 10 |
| agentic loop | 0.792 | 2.50 | 8.88 | 15 |

::: notes
Part 14 refuses to average across `tools`; Part 18 across `bound`. This adds
`budget` — the passages an arm was allowed. An arm that retrieves twice at k=5
has read ten, and its baseline is one call at ten.
:::

## The two intervals

- vs `single k=5`: **+0.250 [+0.083, +0.417]**, and not comparable
- vs `single k=10`: **+0.083 [+0.000, +0.208]**, inside the noise
- 2.92x the calls either way
- the first is the comparison everybody publishes

::: notes
Without the budget column the headline is a context-budget comparison wearing
an agency costume. On joins alone at an equal budget the loop holds 6/6 and the
wide call 4/6 — a targeted second query beats a wider first one.
:::

# The break-even

## Measured here, one tool definition

```
prefix     86   system prompt + tools
question   13   re-sent every call
passage    87   one retrieved chunk

```

- equal budget: the wide call wins at **every** rate
- against `k=20`: they cross at **0.513**
- this corpus's measured retry rate: **0.630**

## The sign, not the size

- the loop is cheaper when it is **rarely needed**
- it buys the right not to pay for a wide context
- and spends a whole call to find out
- reaching for one *because* half your questions need it
  is reaching for the arm that loses at that rate

## Three things that make it reproducible

- the **prefix**: 0.513 here, 0.322 in the capstone
- Part 17 measured a 1.44x spread across runtimes
- the **cap is not the cost**: 1.63 retrievals, not 2
- the average of a quadratic is not the quadratic of an average

::: notes
Nothing about the corpus changed between 0.513 and 0.322; the capstone
registers two tools and a longer system prompt. A break-even without its prefix
is a break-even about somebody else's encoding.
:::

## Passages are prompt

- a retrieval happens **once**
- its passages are re-sent on every call after it
- each grade carries the context it grades
- `sent` is above `fetched` in every arm

::: notes
A cost model that counts retrievals is counting the cheap half. This is the
term every published agentic-RAG comparison leaves out.
:::

# The rewrite

## What is it allowed to know?

```
prompt = REWRITE_PROMPT.format(
    question=original_question)

```

- the loop computes six things every attempt
- the template has a slot for **one**
- `GradingResult.reasoning` is read by the tracer only

## The consequence is mechanical

- a function of the question alone is a constant
- so attempt two re-issues attempt one's query
- the loop ends by exhaustion, not by converging
- nothing reports the difference

::: notes
Not a quality judgement about a prompt — it is counting placeholders in a
string. Part 18's `structural` and Part 17's `losses` at a third boundary.
Adding one field, `attempt`, fixes the mechanism.
:::

# What to do

## Five steps, in this order

- compute the headroom first — it bounds everything
- try a bigger `k` before you try a loop
- score the grader on *can this answer*, both rates
- decide the context policy on purpose; check the chain
- compute the break-even with **your** prefix

## And write the budget down

- an arm that read more passages did not decide better
- three of four things here needed no model
- the one accuracy column is a fact about a fixture
- 24 questions cannot separate two arms, and say so

::: notes
The honest result is not an accuracy comparison. It is a cost model with both
arms' terms written out, and a headroom number you can get before writing any
of it.
:::
