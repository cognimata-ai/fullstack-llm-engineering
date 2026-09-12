% Part 23 — Memory systems in practice, and how to benchmark them
% Fullstack LLM Engineering

# The benchmark that benchmarks nothing

## What the standard harness actually compares

```
Memory     = the whole transcript, every question
No-Memory  = no context at all

```

- neither column contains a memory system
- one is a long-context baseline, the other a control
- the interval between them is left empty
- the notebook's own last exercise asks you to fill it

::: notes
LoCoMo is the standard reference for conversational memory: ten multi-session
conversations, about two thousand questions. The notebook that popularised it
builds the full conversation text, sends the whole thing with each question, and
labels that column Memory.
:::

## LoCoMo is CC BY-NC 4.0

- read from `LICENSE.txt` at source, not from metadata
- this curriculum is a commercial work
- so: read it, characterise it, re-implement, commit none
- `read_locomo()` reads **your** download

::: notes
Same discipline as the reference-only sources in the audit. Everything we
publish about LoCoMo is a measurement or a characterisation, which is a fact
about a published artifact rather than its expression.
:::

## The corpus that ships instead

- three conversations, seven sessions each, 366 turns
- 48 facts, each stated exactly **once**
- 60 questions across all five categories
- 30 properties verified before a byte was written

::: notes
It shares LoCoMo's shape and none of its text: two named speakers, dated
sessions, evidence pointing at turns. Five to ten times smaller, so every cost
ratio reported is a lower bound on LoCoMo's.
:::

# Audit the instrument first

## Three of five category names are wrong

| cat | evidence | multi | derived |
|---|---|---|---|
| 1 | 3.12 | 0.98 | multi-hop |
| 2 | 1.17 | 0.12 | temporal |
| 3 | 2.05 | 0.49 | open-domain |
| 4 | 1.06 | 0.05 | single-hop |
| 5 | 0.00 | 0.00 | adversarial |

::: notes
Circulated as: 1 single-hop, 3 multi-hop, 4 open-ended. Category 1 cites more
than one evidence turn in 98% of questions; category 4 in 5%. Per-category
scores are the entire diagnostic claim, so with the names wrong a system weak at
multi-hop reads as weak at single-hop.
:::

## Derived, not asserted

```
audit = audit_categories(questions)
audit.disagreements
# ((1, 'single-hop', 'multi-hop'),
#  (3, 'multi-hop', 'open-domain'),
#  (4, 'open-ended', 'single-hop'))

```

- no model, no key, no reader
- a different release gets its own answer

## A benchmark is a dataset *and* a protocol

```
stored: When did the refurbishment finish?
asked:  ... Use DATE of CONVERSATION to answer
        with an approximate date.

```

- only the dataset gets shipped
- ask the raw question and you score instruction-following
- adversarial becomes a forced two-way choice

## Dropping category 5 drops the abstention test

- the only category whose answer is *"never said"*
- the only one that can punish a system for inventing
- 444 of 446 rows carry `adversarial_answer`, not `answer`
- the official harness raises `KeyError` on them

::: notes
Both evaluation.py and gpt_utils.py index line['answer'] unconditionally.
Excluding the category is the only reason the harness runs. That is a defect
with a convention standing in front of it.
:::

## Two metrics pay a model to stop talking

```
token_f1   1.000 -> 0.667
bleu1      1.000 -> 0.500
rouge_l    1.000 -> 0.667
key check  1.000 -> 1.000

```

- add one true, relevant clause to a perfect answer
- all three divide by the prediction's length
- Part 11's rule: normalising by what you measure

# Run the middle column

## The ceiling comes first

| arm | ceiling | score | gap |
|---|---|---|---|
| full-context | 1.000 | 0.183 | 0.817 |
| bm25-16 | 0.883 | 0.383 | 0.500 |
| bm25-8 | 0.850 | 0.367 | 0.483 |
| window-16 | 0.150 | 0.050 | 0.100 |
| no-context | 0.150 | 0.150 | 0.000 |

::: notes
Set membership, no reader. The gap belongs to the reader, not the memory, and it
is not a constant: it grows with the context handed over, because a reader
ranking four hundred sentences is choosing among four hundred distractors.
:::

## The "Memory" column is not an upper bound

- it is the ceiling for **information**
- it is not the ceiling for **answers**
- eight retrieved turns score twice as well
- on a ninth of the tokens

::: notes
More context and better answers are two axes. A stronger reader narrows the gap;
it does not make the two axes one.
:::

## The ceiling sees what the score cannot

```
full-context  ceiling 1.000   score 0.183
headerless    ceiling 0.950   score 0.183

```

- stripping session dates costs three questions
- all temporal, and the score does not move
- the fixed reader could not use a header either way

## The arm with everything never abstains

```
full-context  adversarial 0.000
no-context    adversarial 1.000

```

- the one column where having no memory scores well
- and the column the convention removes

# The bill

## The answer flips on the prompt cache

| basis | full | bm25-8 | ratio |
|---|---|---|---|
| list | 0.71618 | 0.08117 | 8.82x |
| cached | 0.11843 | 0.10146 | 1.17x |

::: notes
A benchmark asks many questions of one frozen transcript, so the transcript is a
stable prefix: the best case a cache has. A store's prefix is chosen by the
question, so it moves every time, and being short it is below cache_min_tokens.
The slopes cross at about 39 questions per transcript; LoCoMo asks 200.
:::

## A benchmark's cost is not a product's cost

- one transcript, many questions — flatters long context
- a product's conversation grows and is never asked twice
- the crossing moves with your harness, not your product
- so quote the depth with the number

## Fewer tokens, more money

```
window-16   22,786 tokens   $0.14241
window-32   40,272 tokens   $0.03740

```

- 1.8x the tokens, 3.8x **less** money
- the smaller prefix is under the cache floor
- the marker is ignored with no error

## The order nobody specifies

```
full-context  grouped 0.11843
              interleaved 0.89523   7.56x

```

- same questions, same answers, same accuracy
- only the sequence changed
- quote the order or the cost figure is not reproducible

# The frameworks

## Measured, not run

| framework | MB | imports | reports |
|---|---|---|---|
| letta | 10 | yes | 6 of 7 |
| graphiti | 78 | no | 2 of 7 |
| zep | 10 | yes | 1 of 7 |
| mem0 | 113 | yes | 0 of 7 |

::: notes
None is a dependency. Every one needs a network and a model to do the thing a
bake-off compares, because the write path is a model call. Admitting one would
not make a CI check real; it would make CI need a credit card. That is the
opposite of why langgraph and mcp were admitted.
:::

## Three things the table says

- the ordering does not follow popularity
- no framework reports a cost in **money**
- a client's size is not the system's size

::: notes
Letta's client is 10 MB and its server is 596 MB with an ONNX runtime — wrong by
a factor of sixty. Zep's two accounting fields are both stopwatches, and a
stopwatch is not a budget.
:::

## graphiti-core 0.30.2 does not import

```
import httpx
# ModuleNotFoundError: No module named 'httpx'

```

- never declared; relied on getting it from `openai`
- `openai>=1.91.0` now resolves to 2.x, which uses `httpx2`
- an undeclared dependency is a promise you forgot

# What to carry away

## The procedure

- derive the category names; do not inherit them
- write the protocol down beside the dataset
- compute each arm's ceiling **before** scoring
- hold the reader fixed, weak and offline
- price both bases and quote the question order

## The finding

- the pool publishes the ceiling and the floor
- the column between them beats the published one
- twice over, on a ninth of the tokens
- and the experiment needs no key and takes an afternoon
